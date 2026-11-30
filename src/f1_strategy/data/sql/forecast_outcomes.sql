-- Retrospective outcome of every T1 origin (scoring only): how its stint ended (stint_ends)
-- and the finished race's population flags. Needs the origin_frame and stint_ends tables.
SELECT o.season, o.session_key, o.driver_number, o.stint_number,
       x.stint_len, x.is_final, x.end_type, e.dry, e.eligible AS race_eligible
FROM origin_frame o
JOIN stint_ends x USING (session_key, driver_number, stint_number)
JOIN race_eligibility e USING (session_key)
ORDER BY o.session_key, o.driver_number, o.stint_number;
