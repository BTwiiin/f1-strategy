-- Canonical stints (docs/data_quality.md): a stint is a tyre set. Zero-length OpenF1 stints
-- are dropped and boundaries reconstructed. Boundary of OpenF1 stint k >= 2 with start s:
--   lap s is a pit-out lap           -> s    (pit_out)
--   else lap s+1 is a pit-out lap    -> s+1  (shifted: OpenF1 started the stint on the in-lap)
--   else                             -> s    (openf1, unconfirmed)
-- decided_at is when lap s (pit-out) or the following lap resolves the rule.
-- OpenF1 opens a stint at every pit-lane passage. In a race, an OpenF1 stint on the previous
-- stint's compound whose tyre age continues it exactly (over OpenF1's own starts) is the same
-- set: it is a continuation, not a stint. Its row stays here, so its decision time still
-- bounds the availability of the laps around it (lap_features) and of its pit passage
-- (pit_stops); stint_number counts sets.

CREATE TEMP TABLE stint_bounds AS
WITH r AS (
    SELECT x.*, row_number() OVER w AS k,
           coalesce(s.session_name = 'Race' AND x.compound = lag(x.compound) OVER w
                    AND x.tyre_age_at_start = lag(x.tyre_age_at_start) OVER w
                        + (x.lap_start - lag(x.lap_start) OVER w), false) AS continuation
    FROM src_stints x JOIN stg_sessions s ON s.session_key = x.session_key
    WHERE x.lap_end IS NULL OR x.lap_end >= x.lap_start
    WINDOW w AS (PARTITION BY x.session_key, x.driver_number ORDER BY x.stint_number)),
o AS (
    SELECT *, sum((NOT continuation)::INT) OVER (
                  PARTITION BY session_key, driver_number ORDER BY k) AS set_number
    FROM r),
b AS (
    SELECT o.session_key, o.driver_number, o.k, o.set_number AS stint_number, o.continuation,
           o.compound, o.tyre_age_at_start, o.lap_start AS openf1_lap_start,
           o.lap_end AS openf1_lap_end,
           CASE WHEN o.k = 1 OR a.pit_out THEN o.lap_start
                WHEN a.next_ok AND a.next_lap = o.lap_start + 1 AND a.next_pit_out
                THEN o.lap_start + 1 ELSE o.lap_start END AS lap_start,
           CASE WHEN o.k = 1 THEN 'first' WHEN a.pit_out THEN 'pit_out'
                WHEN a.next_ok AND a.next_lap = o.lap_start + 1 AND a.next_pit_out
                THEN 'shifted' ELSE 'openf1' END AS boundary_source,
           CASE WHEN a.lap_number IS NULL THEN NULL
                WHEN o.k = 1 OR a.pit_out THEN a.t_begin ELSE a.next_dec END AS decided_at
    FROM o LEFT JOIN lap_base a ON a.session_key = o.session_key
        AND a.driver_number = o.driver_number AND a.lap_number = o.lap_start)
-- A set's OpenF1 range ends with its last OpenF1 stint.
SELECT b.*,
       last_value(openf1_lap_end) OVER g AS set_openf1_lap_end,
       last_value(boundary_source = 'shifted') OVER g AS set_end_shifted
FROM b
WINDOW g AS (PARTITION BY session_key, driver_number, stint_number ORDER BY k
             ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING);

-- Track state at each lap's start (FINISHED marks laps after a finish).
CREATE TEMP TABLE lap_state AS
SELECT l.session_key, l.driver_number, l.lap_number, t.kind AS state_at_start
FROM lap_base l LEFT JOIN track_status t ON t.session_key = l.session_key
    AND t.sector IS NULL AND t.kind NOT IN ('YELLOW', 'DOUBLE_YELLOW')
    AND t.start_at <= l.date_start
    AND (t.end_at IS NULL OR t.end_at > l.date_start);

-- A stint ends before the earliest later stint start (OpenF1 starts are not always
-- increasing in practice sessions); the last stint keeps the OpenF1 length of its set, moved
-- with a shifted start, clipped to the driver's last lap. A stint may end up empty, never
-- negative.
CREATE TABLE stints_clean AS
WITH m AS (
    SELECT session_key, driver_number, max(lap_number) AS max_lap
    FROM lap_base GROUP BY ALL),
-- Laps after the first finish following a stint's start never extend it (cool-down
-- and phantom laps are logged after the chequered flag).
fin AS (
    SELECT b.session_key, b.driver_number, b.stint_number,
           (SELECT max(l.lap_number) FROM lap_base l WHERE l.session_key = b.session_key
            AND l.driver_number = b.driver_number
            AND l.t_begin < a.finish_after) AS max_before_finish
    FROM stint_bounds b JOIN lap_base a ON a.session_key = b.session_key
        AND a.driver_number = b.driver_number AND a.lap_number = b.lap_start
    WHERE a.finish_after IS NOT NULL AND NOT b.continuation),
b AS (
    SELECT b.*,
           min(b.lap_start) OVER (
               PARTITION BY session_key, driver_number ORDER BY stint_number
               ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING)
               AS later_start,
           lead(b.decided_at) OVER w AS next_dec,
           lead(b.stint_number) OVER w IS NULL AS is_last
    FROM stint_bounds b WHERE NOT b.continuation
    WINDOW w AS (PARTITION BY session_key, driver_number ORDER BY stint_number)),
e AS (
    SELECT b.*, greatest(lap_start - 1, CASE
        WHEN NOT is_last THEN later_start - 1
        ELSE least(coalesce(set_openf1_lap_end + set_end_shifted::INT,
                            m.max_lap), coalesce(fin.max_before_finish, m.max_lap))
        END) AS lap_end
    FROM b LEFT JOIN m USING (session_key, driver_number)
    LEFT JOIN fin USING (session_key, driver_number, stint_number))
SELECT e.session_key, s.meeting_key, s.year AS season, s.session_name, e.driver_number,
       e.stint_number, e.lap_start, e.lap_end, e.compound, n.compound_code,
       e.tyre_age_at_start, e.boundary_source, e.openf1_lap_start,
       e.decided_at AS available_at,
       CASE WHEN NOT e.is_last THEN e.next_dec
            WHEN le.finish_after IS NOT NULL AND le.available_at IS NOT NULL
            THEN greatest(le.available_at, le.finish_after) END AS end_available_at
FROM e JOIN stg_sessions s ON s.session_key = e.session_key
LEFT JOIN ref_tyre_nomination n ON n.meeting_key = s.meeting_key AND n.compound = e.compound
LEFT JOIN lap_base le ON le.session_key = e.session_key
    AND le.driver_number = e.driver_number AND le.lap_number = e.lap_end
ORDER BY ALL;
