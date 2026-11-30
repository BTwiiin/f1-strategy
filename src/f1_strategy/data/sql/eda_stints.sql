-- One row per race stint with its retrospective end type (M4 exploratory analysis; never a
-- forecast input). Needs the laps_final view and the stint_ends table (end types and
-- stint lengths are defined there). laps_remaining_at_start uses the scheduled distance only
-- (known before the race).

CREATE OR REPLACE TEMP TABLE eda_stints AS
SELECT s.season, s.session_key, s.meeting_key, ses.date_start AS race_start,
       ses.circuit_key, ses.circuit_short_name,
       s.driver_number, s.stint_number, x.stint_index, s.compound, s.compound_code,
       s.tyre_age_at_start, s.tyre_age_at_start = 0 AS new_set, s.boundary_source,
       s.lap_start, s.lap_end, x.stint_len, x.clean_laps, x.is_final,
       e.scheduled_race_laps, e.race_laps_completed, e.dry, e.eligible,
       e.scheduled_race_laps - s.lap_start + 1 AS laps_remaining_at_start,
       x.end_type
FROM stints_clean s
JOIN stint_ends x USING (session_key, driver_number, stint_number)
JOIN race_eligibility e USING (session_key)
JOIN stg_sessions ses USING (session_key)
WHERE s.session_name = 'Race';
