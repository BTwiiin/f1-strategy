-- L2 (forecasts unchanged when future records change): rewrite every derived record that
-- becomes available at or after getvariable('t'), so that a forecast with t0 <= t must not
-- change. The fitted stint (available exactly at t0)
-- is read at t0 by contract, so stint records are scrambled only strictly after t.
UPDATE laps_clean
SET lap_duration = lap_duration + 7.0,
    -- clean laps become excluded; excluded laps with a lap time become clean
    base_reason = CASE WHEN base_reason IS NULL THEN 'outlier'
                       WHEN lap_duration IS NULL THEN base_reason END
WHERE available_at >= getvariable('t');

UPDATE stints_clean
SET compound_code = 'C5', tyre_age_at_start = tyre_age_at_start + 11
WHERE available_at > getvariable('t');

UPDATE stints_clean SET lap_end = lap_end + 3 WHERE end_available_at >= getvariable('t');

-- Deletions issued after t of every race lap already known: in force only after t.
INSERT INTO lap_deletions
SELECT session_key, driver_number, lap_number, 'deleted',
       getvariable('t') + INTERVAL 1 SECOND, 'scrambled', getvariable('t') + INTERVAL 1 SECOND
FROM laps_clean
WHERE session_name = 'Race' AND available_at < getvariable('t');

UPDATE race_eligibility
SET dry = NOT dry, eligible = NOT eligible
WHERE available_at >= getvariable('t');

UPDATE pit_stops SET lane_duration = lane_duration + 30 WHERE available_at >= getvariable('t');
