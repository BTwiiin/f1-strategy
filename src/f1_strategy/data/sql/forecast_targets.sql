-- T1 targets (scoring only): clean laps of each origin's stint at stint laps <= $max_stint_lap
-- under the final classification (deletions as finally standing), with the stint's end type
-- for the censoring diagnostic (H8). Needs origin_frame, laps_final and stint_ends.
SELECT o.season, o.session_key, o.driver_number, o.stint_number,
       l.stint_lap, l.lap_number, l.tyre_age, l.lap_duration, x.end_type
FROM origin_frame o
JOIN laps_final l
    ON l.session_key = o.session_key AND l.driver_number = o.driver_number
   AND l.stint_number = o.stint_number
JOIN stint_ends x
    ON x.session_key = o.session_key AND x.driver_number = o.driver_number
   AND x.stint_number = o.stint_number
WHERE l.session_name = 'Race' AND l.exclusion_reason IS NULL AND l.stint_lap <= $max_stint_lap
ORDER BY o.session_key, o.driver_number, o.stint_number, l.stint_lap;
