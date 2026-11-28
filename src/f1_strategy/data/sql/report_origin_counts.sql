-- Candidate next-stint origins per season.
SELECT season,
       count(*) AS candidate_origins,
       count(*) FILTER (eligible) AS eligible,
       count(*) FILTER (eligible AND race_ok) AS eligible_in_eligible_races,
       count(*) FILTER (eligible AND len(targets) > 0) AS with_clean_target
FROM origins
GROUP BY season
ORDER BY season
