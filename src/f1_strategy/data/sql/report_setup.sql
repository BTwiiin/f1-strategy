-- Working tables for the lap coverage report (reports/laps_dev.md). Needs the laps_final
-- view. Variables: min_stints_per_age, min_races_per_age, min_clean_laps_before_origin,
-- max_stint_lap.

-- Race laps with their (retrospective) race eligibility.
CREATE TEMP VIEW race_laps AS
SELECT l.*, e.dry, e.eligible
FROM laps_final l
JOIN race_eligibility e USING (session_key)
WHERE l.session_name = 'Race';

-- Compound x tyre-age support from clean race laps, pooled over the development seasons.
CREATE TEMP TABLE support AS
SELECT compound_code, tyre_age,
       count(DISTINCT (session_key, driver_number, stint_number)) AS stints,
       count(DISTINCT session_key) AS races
FROM race_laps
WHERE exclusion_reason IS NULL
GROUP BY ALL;

-- Unbroken supported run per compound, starting at the first supported age.
CREATE TEMP TABLE support_run AS
WITH supported AS (
    SELECT compound_code, tyre_age
    FROM support
    WHERE stints >= getvariable('min_stints_per_age')
      AND races >= getvariable('min_races_per_age')
),
first_ok AS (
    SELECT compound_code, min(tyre_age) AS first_age FROM supported GROUP BY 1
),
first_gap AS (
    -- First unsupported age after the first supported one.
    SELECT f.compound_code, f.first_age, min(a.age) AS gap
    FROM first_ok f, range(1, 201) AS a(age)
    WHERE a.age > f.first_age
      AND NOT EXISTS (SELECT 1 FROM supported s
                      WHERE s.compound_code = f.compound_code AND s.tyre_age = a.age)
    GROUP BY ALL
)
SELECT c.compound_code,
       g.first_age AS first_supported_age,
       g.gap - 1 AS supported_run_end,
       (SELECT max(tyre_age) FROM support x WHERE x.compound_code = c.compound_code)
           AS max_clean_age
FROM (SELECT DISTINCT compound_code FROM support) c
LEFT JOIN first_gap g USING (compound_code);

-- Candidate next-stint (T1) origins. Clean laps before t0 are counted as known at t0:
-- available before it, with deletions in force at t0. Targets and stint length use the final
-- classification (scoring only).
CREATE TEMP TABLE origins AS
WITH candidates AS (
    SELECT s.season, s.session_key, s.driver_number, s.stint_number,
           e.eligible AS race_ok,
           out_lap.date_start AS t0
    FROM stints_clean s
    JOIN race_eligibility e USING (session_key)
    LEFT JOIN laps_clean out_lap
        ON out_lap.session_key = s.session_key AND out_lap.driver_number = s.driver_number
       AND out_lap.lap_number = s.lap_start
    WHERE s.session_name = 'Race' AND s.stint_number >= 2 AND e.dry
      AND s.compound IN ('SOFT', 'MEDIUM', 'HARD')
      AND s.boundary_source IN ('pit_out', 'shifted')
),
measured AS (
    SELECT c.*,
           (SELECT count(*)
            FROM laps_clean b
            WHERE b.session_key = c.session_key AND b.driver_number = c.driver_number
              AND b.base_reason IS NULL AND b.available_at < c.t0
              AND coalesce((SELECT last(d.action ORDER BY d.event_at, d.action)
                            FROM lap_deletions d
                            WHERE d.session_key = b.session_key
                              AND d.driver_number = b.driver_number
                              AND d.lap_number = b.lap_number
                              AND d.event_at < c.t0), '') <> 'deleted'
           ) AS clean_before,
           (SELECT max(t.stint_lap)
            FROM laps_final t
            WHERE t.session_key = c.session_key AND t.driver_number = c.driver_number
              AND t.stint_number = c.stint_number) AS stint_len,
           coalesce((SELECT list(t.stint_lap ORDER BY t.stint_lap)
                     FROM laps_final t
                     WHERE t.session_key = c.session_key AND t.driver_number = c.driver_number
                       AND t.stint_number = c.stint_number
                       AND t.exclusion_reason IS NULL
                       AND t.stint_lap <= getvariable('max_stint_lap')), []) AS targets
    FROM candidates c
)
SELECT *,
       clean_before >= getvariable('min_clean_laps_before_origin') AND t0 IS NOT NULL
           AS eligible
FROM measured;
