-- Stints as the cache would show them at time t: a stint is listed once its first lap number
-- is reached, and a running stint ends at the driver's last started lap.
-- Needs the truncated raw_laps. Variable: sessions.

CREATE TABLE raw_stints AS
SELECT s.* REPLACE (least(s.lap_end, m.max_lap) AS lap_end)
FROM src.raw_stints s
JOIN (SELECT session_key, driver_number, max(lap_number) AS max_lap
      FROM raw_laps GROUP BY ALL) m USING (session_key, driver_number)
WHERE list_contains(getvariable('sessions'), s.session_key)
  AND s.lap_start <= m.max_lap;
