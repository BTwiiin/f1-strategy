-- Race report (M9): season, circuit and scheduled race of one race session in the database
-- opened (the development database only).
SELECT s.year, s.circuit_short_name, r.meeting_name, r.race_laps, r.event_rules
FROM stg_sessions s
JOIN ref_event_rules r USING (meeting_key)
WHERE s.session_key = $session_key AND s.session_name = 'Race';
