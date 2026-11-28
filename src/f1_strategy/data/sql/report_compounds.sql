-- Clean race laps by compound designation and season.
SELECT compound_code, season,
       count(*) AS clean_laps,
       count(DISTINCT (session_key, driver_number, stint_number)) AS stints,
       count(DISTINCT session_key) AS races,
       string_agg(DISTINCT compound, '/' ORDER BY compound) AS labels
FROM race_laps
WHERE exclusion_reason IS NULL
GROUP BY ALL
ORDER BY ALL
