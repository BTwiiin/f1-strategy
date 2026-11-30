-- Qualifying gap per driver-weekend (M4, N6): the driver's best clean qualifying lap on
-- their softest compound with a clean lap, relative to the best lap of any driver on that
-- same compound. Compound-matching handles the alternative tyre allocation (2023 Hungary,
-- Italy), where Q1/Q2 used prescribed harder compounds. Needs laps_final.

WITH best AS (
    SELECT season, meeting_key, driver_number, compound, min(lap_duration) AS best_lap
    FROM laps_final
    WHERE session_name = 'Qualifying' AND exclusion_reason IS NULL
      AND compound IN ('SOFT', 'MEDIUM', 'HARD')
    GROUP BY ALL
),
softest AS (
    SELECT *, row_number() OVER (
               PARTITION BY meeting_key, driver_number
               ORDER BY CASE compound WHEN 'SOFT' THEN 0 WHEN 'MEDIUM' THEN 1 ELSE 2 END) AS k
    FROM best
)
SELECT season, meeting_key, driver_number, compound,
       best_lap / min(best_lap) OVER (PARTITION BY meeting_key, compound) - 1 AS quali_gap
FROM softest
WHERE k = 1
ORDER BY meeting_key, driver_number;
