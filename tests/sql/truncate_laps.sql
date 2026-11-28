-- Laps as the cache would show them at time t: laps started before t (a lap without a start
-- time counts once the next lap has started); a lap still running has no timing yet. Timing
-- is recorded at the line, so a lap is complete once its computed end or the next lap's start
-- has passed (the two differ by timing jitter). Variables: t, sessions.

CREATE TABLE raw_laps AS
WITH laps AS (
    SELECT *,
           lead(date_start) OVER (PARTITION BY session_key, driver_number
                                  ORDER BY lap_number) AS next_start,
           date_start + to_microseconds(CAST(lap_duration * 1e6 AS BIGINT)) AS computed_end
    FROM src.raw_laps
    WHERE list_contains(getvariable('sessions'), session_key)
),
marked AS (
    SELECT *,
           coalesce(computed_end < getvariable('t'), false)
               OR coalesce(next_start < getvariable('t'), false) AS complete
    FROM laps
    WHERE date_start < getvariable('t')
       OR (date_start IS NULL AND next_start < getvariable('t'))
)
SELECT * EXCLUDE (next_start, computed_end, complete) REPLACE (
           CASE WHEN complete THEN lap_duration END AS lap_duration,
           CASE WHEN complete THEN duration_sector_1 END AS duration_sector_1,
           CASE WHEN complete THEN duration_sector_2 END AS duration_sector_2,
           CASE WHEN complete THEN duration_sector_3 END AS duration_sector_3)
FROM marked;
