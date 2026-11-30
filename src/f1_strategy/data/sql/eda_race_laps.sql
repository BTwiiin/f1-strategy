-- Race laps joined to their stint (eda_stints) and team, with the final classification
-- (M4 exploratory analysis; retrospective, never a forecast input). Needs laps_final and
-- eda_stints.

SELECT l.season, l.session_key, l.meeting_key, s.race_start, s.circuit_key, l.driver_number,
       d.team_name, l.lap_number, l.lap_duration, l.stint_number, s.stint_index,
       l.compound, l.compound_code, l.tyre_age, l.stint_lap, s.tyre_age_at_start, s.new_set,
       s.stint_len, s.is_final, s.end_type, s.laps_remaining_at_start,
       s.scheduled_race_laps, s.dry, s.eligible,
       l.exclusion_reason IS NULL AS clean, coalesce(l.exclusion_reason, '') AS reason,
       l.single_yellow, l.track_temperature, l.air_temperature,
       l.interval_ahead_s, l.interval_kind, l.position
FROM laps_final l
JOIN eda_stints s USING (session_key, driver_number, stint_number)
LEFT JOIN stg_drivers d
    ON d.session_key = l.session_key AND d.driver_number = l.driver_number
WHERE l.session_name = 'Race'
ORDER BY l.session_key, l.driver_number, l.lap_number;
