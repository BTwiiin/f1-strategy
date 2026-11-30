-- How each race stint ended, retrospectively (scoring and analysis only; never a forecast
-- input). Needs the laps_final and result_status views (canonical.create_result_status).
--   pit_green / pit_neutralised / pit_red_flag: ended by a stop (pit_stops flags);
--     green-flag stops are the team's choice (endogenous censoring, H8).
--   race_end: the driver's final stint of a classified finish, ended by the chequered flag
--     (administrative censoring).
--   retired: the final stint of a DNF, DNS or DSQ.
-- stint_len and clean_laps count the stint's laps under the final classification.

CREATE OR REPLACE TEMP TABLE stint_ends AS
WITH s AS (
    SELECT session_key, driver_number, stint_number, lap_end,
           lead(stint_number) OVER w IS NULL AS is_final,
           row_number() OVER w AS stint_index
    FROM stints_clean
    WHERE session_name = 'Race'
    WINDOW w AS (PARTITION BY session_key, driver_number ORDER BY stint_number)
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
SELECT s.session_key, s.driver_number, s.stint_number, s.stint_index, s.is_final,
       coalesce(len.stint_len, 0) AS stint_len, coalesce(len.clean_laps, 0) AS clean_laps,
       CASE
           WHEN NOT s.is_final THEN
               CASE WHEN p.red_flag THEN 'pit_red_flag'
                    WHEN p.neutralised_window THEN 'pit_neutralised'
                    ELSE 'pit_green' END
           WHEN coalesce(r.dnf OR r.dns OR r.dsq, true) THEN 'retired'
           ELSE 'race_end'
       END AS end_type
FROM s
LEFT JOIN len USING (session_key, driver_number, stint_number)
LEFT JOIN pit p
    ON p.session_key = s.session_key AND p.driver_number = s.driver_number
   AND p.in_lap = s.lap_end
LEFT JOIN result_status r
    ON r.session_key = s.session_key AND r.driver_number = s.driver_number;
