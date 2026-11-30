-- One row per race stint with its retrospective end type (M4 exploratory analysis; never a
-- forecast input). Needs the laps_final view.
--   pit_green / pit_neutralised / pit_red_flag: ended by a stop (pit_stops flags).
--   race_end: the driver's final stint of a classified finish (administrative censoring).
--   retired:  the final stint of a DNF, DNS or DSQ.
-- laps_remaining_at_start uses the scheduled distance only (known before the race).

CREATE OR REPLACE TEMP TABLE eda_stints AS
WITH s AS (
    SELECT s.*,
           lead(s.stint_number) OVER w IS NULL AS is_final,
           row_number() OVER w AS stint_index
    FROM stints_clean s
    WHERE s.session_name = 'Race'
    WINDOW w AS (PARTITION BY s.session_key, s.driver_number ORDER BY s.stint_number)
),
-- A few in-laps carry more than one pit_stops row; any flag on any row counts.
pit AS (
    SELECT session_key, driver_number, in_lap,
           bool_or(red_flag) AS red_flag, bool_or(neutralised_window) AS neutralised_window
    FROM pit_stops
    WHERE session_name = 'Race'
    GROUP BY ALL
),
len AS (
    SELECT session_key, driver_number, stint_number,
           max(stint_lap) AS stint_len,
           count(*) FILTER (WHERE exclusion_reason IS NULL) AS clean_laps
    FROM laps_final
    WHERE session_name = 'Race'
    GROUP BY ALL
)
SELECT s.season, s.session_key, s.meeting_key, ses.date_start AS race_start,
       ses.circuit_key, ses.circuit_short_name,
       s.driver_number, s.stint_number, s.stint_index, s.compound, s.compound_code,
       s.tyre_age_at_start, s.tyre_age_at_start = 0 AS new_set, s.boundary_source,
       s.lap_start, s.lap_end, coalesce(len.stint_len, 0) AS stint_len,
       coalesce(len.clean_laps, 0) AS clean_laps, s.is_final,
       e.scheduled_race_laps, e.race_laps_completed, e.dry, e.eligible,
       e.scheduled_race_laps - s.lap_start + 1 AS laps_remaining_at_start,
       CASE
           WHEN NOT s.is_final THEN
               CASE WHEN p.red_flag THEN 'pit_red_flag'
                    WHEN p.neutralised_window THEN 'pit_neutralised'
                    ELSE 'pit_green' END
           WHEN coalesce(r.dnf OR r.dns OR r.dsq, true) THEN 'retired'
           ELSE 'race_end'
       END AS end_type
FROM s
JOIN race_eligibility e USING (session_key)
JOIN stg_sessions ses USING (session_key)
LEFT JOIN len USING (session_key, driver_number, stint_number)
LEFT JOIN pit p
    ON p.session_key = s.session_key AND p.driver_number = s.driver_number
   AND p.in_lap = s.lap_end
LEFT JOIN stg_session_result r
    ON r.session_key = s.session_key AND r.driver_number = s.driver_number;
