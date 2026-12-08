-- L14b (GBM training-row features): rewrite the raw sources of F4 and F5 dated at or after
-- getvariable('t') (available_at = date for these records); scramble_after.sql covers laps,
-- stints, deletions, race flags and pit stops.
UPDATE raw_weather SET track_temperature = track_temperature + 25 WHERE date >= getvariable('t');
UPDATE raw_intervals SET interval = '999.0' WHERE date >= getvariable('t');
UPDATE raw_position SET position = 99 WHERE date >= getvariable('t');
