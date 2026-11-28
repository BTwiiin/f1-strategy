-- Per horizon h, shares of the eligible origins: stint survival, a clean target exactly at
-- stint lap h, and at least one clean target at stint laps <= h (cumulative coverage).
-- Variable: horizons.
SELECT season, h,
       count(*) AS eligible,
       avg((stint_len >= h)::INT) AS reached_h,
       avg(list_contains(targets, h)::INT) AS target_at_h,
       avg(coalesce(list_min(targets) <= h, false)::INT) AS coverage_h
FROM origins, unnest(getvariable('horizons')) AS u(h)
WHERE eligible
GROUP BY ALL
ORDER BY season, h
