-- Per-lap features used by the classification: canonical stint and tyre age, pit laps,
-- track-status overlaps, wet conditions, restart laps and timing consistency.
-- row_available_at: when every input that could change the lap's classification is known
-- (NULL when it can never be decided).
-- Variables: timing_tolerance_s, sector_tolerance_s.

CREATE TEMP TABLE lap_feat AS
WITH st AS (
    SELECT l.session_key, l.driver_number, l.lap_number, s.stint_number, s.compound,
           s.compound_code, s.lap_start AS stint_start,
           s.tyre_age_at_start + (l.lap_number - s.lap_start) + 1 AS tyre_age,
           l.lap_number - s.lap_start + 1 AS stint_lap
    FROM lap_base l JOIN stints_clean s ON s.session_key = l.session_key
        AND s.driver_number = l.driver_number
        AND l.lap_number BETWEEN s.lap_start AND s.lap_end),
starts AS (SELECT session_key, driver_number, lap_start FROM stints_clean
           WHERE stint_number > 1),
-- Undecided OpenF1 boundaries within one lap (continuations included) make the lap's stint
-- and pit status open.
dec AS (
    SELECT l.session_key, l.driver_number, l.lap_number,
           bool_or(b.decided_at IS NULL) AS undecided, max(b.decided_at) AS decided_at
    FROM lap_base l JOIN stint_bounds b ON b.session_key = l.session_key
        AND b.driver_number = l.driver_number AND b.k > 1
        AND b.openf1_lap_start BETWEEN l.lap_number - 1 AND l.lap_number + 1
    GROUP BY ALL),
ov AS (
    SELECT l.session_key, l.driver_number, l.lap_number,
           bool_or(t.kind IN ('SC', 'VSC')) AS neutralised,
           bool_or(t.kind = 'RED') AS red_flag,
           bool_or(t.kind = 'UNKNOWN') AS status_unknown,
           bool_or(t.kind = 'DOUBLE_YELLOW') AS double_yellow,
           bool_or(t.kind = 'YELLOW') AS single_yellow
    FROM lap_base l JOIN track_status t ON t.session_key = l.session_key
        AND t.start_at < l.date_end AND (t.end_at IS NULL OR t.end_at > l.date_start)
    GROUP BY ALL),
firsts AS (
    SELECT l.session_key, l.driver_number, min(l.lap_number) AS lap_number
    FROM restarts r JOIN lap_base l ON l.session_key = r.session_key
        -- Lap 1 is already first_lap; OpenF1 can restamp it with the last SESSION STARTED.
        AND l.date_start >= r.event_at AND l.lap_number > 1
    GROUP BY l.session_key, l.driver_number, r.event_at)
SELECT l.*, st.stint_number, st.compound, st.compound_code, st.tyre_age, st.stint_lap,
       ls.state_at_start,
       (l.lap_number > 1 AND l.pit_out)
           OR EXISTS (SELECT 1 FROM starts x WHERE x.session_key = l.session_key
                      AND x.driver_number = l.driver_number
                      AND x.lap_start = l.lap_number) AS is_out_lap,
       (l.next_ok AND l.next_lap = l.lap_number + 1 AND l.next_pit_out)
           OR EXISTS (SELECT 1 FROM starts x WHERE x.session_key = l.session_key
                      AND x.driver_number = l.driver_number
                      AND x.lap_start = l.lap_number + 1) AS is_in_lap,
       coalesce(ov.neutralised, false) AS neutralised,
       coalesce(ov.red_flag, false) AS red_flag,
       coalesce(ov.status_unknown, false) AS status_unknown,
       coalesce(ov.double_yellow, false) AS double_yellow,
       coalesce(ov.single_yellow, false) AS single_yellow,
       st.compound IN ('INTERMEDIATE', 'WET') OR EXISTS (
           -- Canonical stints: OpenF1's record can start on the in-lap, before the
           -- tyre change is observable (data_quality.md).
           SELECT 1 FROM stints_clean w WHERE w.session_key = l.session_key
           AND w.compound IN ('INTERMEDIATE', 'WET') AND w.available_at < l.date_end) AS wet_conditions,
       (l.session_name = 'Race' AND l.lap_number = 1)
           OR (l.session_name = 'Race' AND EXISTS (
               SELECT 1 FROM firsts f WHERE f.session_key = l.session_key
               AND f.driver_number = l.driver_number AND f.lap_number = l.lap_number))
           AS first_lap,
       (l.next_ok AND l.next_lap <> l.lap_number + 1)
           OR (l.next_ok AND l.next_lap = l.lap_number + 1 AND
               abs(epoch(l.next_start - l.date_start) - l.lap_duration)
               > getvariable('timing_tolerance_s'))
           OR abs(l.duration_sector_1 + l.duration_sector_2 + l.duration_sector_3
                  - l.lap_duration) > getvariable('sector_tolerance_s') AS timing_inconsistent,
       CASE WHEN l.available_at IS NULL OR l.next_dec IS NULL
                 OR coalesce(dec.undecided, false) THEN NULL
            ELSE greatest(l.available_at, l.next_dec,
                          coalesce(dec.decided_at, l.available_at)) END AS row_available_at
FROM lap_base l
LEFT JOIN st USING (session_key, driver_number, lap_number)
LEFT JOIN dec USING (session_key, driver_number, lap_number)
LEFT JOIN ov USING (session_key, driver_number, lap_number)
LEFT JOIN lap_state ls USING (session_key, driver_number, lap_number);
