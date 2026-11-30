-- Practice long runs (M4, N6). Structural filter, no outcome information: within a practice
-- stint on a dry compound, clean laps within getvariable('long_run_band') (relative) of the
-- stint's median clean lap; a long run has at least getvariable('long_run_min_laps') of them.
-- The band drops cool-down and push laps of mixed programmes. Needs laps_final.

WITH p AS (
    SELECT l.*, median(lap_duration) OVER (
               PARTITION BY session_key, driver_number, stint_number) AS stint_median
    FROM laps_final l
    WHERE session_name LIKE 'Practice%' AND exclusion_reason IS NULL
      AND compound IN ('SOFT', 'MEDIUM', 'HARD')
),
kept AS (
    SELECT * FROM p
    WHERE abs(lap_duration / stint_median - 1) <= getvariable('long_run_band')
)
SELECT season, meeting_key, session_name, driver_number, stint_number, compound,
       compound_code, count(*) AS n_laps, min(tyre_age) AS first_age, max(tyre_age) AS last_age,
       median(lap_duration) AS median_lap, regr_slope(lap_duration, tyre_age) AS net_slope
FROM kept
GROUP BY ALL
HAVING count(*) >= getvariable('long_run_min_laps')
ORDER BY meeting_key, driver_number, session_name, stint_number;
