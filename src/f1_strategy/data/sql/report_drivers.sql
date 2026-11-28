-- Clean race laps by driver and season.
SELECT season, driver_number,
       count(*) FILTER (compound = 'SOFT') AS soft,
       count(*) FILTER (compound = 'MEDIUM') AS medium,
       count(*) FILTER (compound = 'HARD') AS hard,
       count(*) AS clean,
       count(DISTINCT session_key) AS races
FROM race_laps
WHERE exclusion_reason IS NULL
GROUP BY ALL
ORDER BY season, clean DESC, driver_number
