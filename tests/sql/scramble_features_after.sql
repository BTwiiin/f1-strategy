-- L2 for the GBM feature groups: rewrite the raw weather, interval and position records dated
-- at or after getvariable('t') (their available_at is their date), on top of scramble_after.sql.
UPDATE raw_weather SET track_temperature = track_temperature + 20 WHERE date >= getvariable('t');
UPDATE raw_intervals SET interval = '9.999'::JSON WHERE date >= getvariable('t');
UPDATE raw_position SET position = 21 - position WHERE date >= getvariable('t');
