-- One row per race: lap coverage, retrospective eligibility and stint-boundary quality.
SELECT s.year AS season,
       m.meeting_name AS race,
       count(l.lap_number) AS laps,
       count(*) FILTER (l.exclusion_reason IS NULL) AS clean,
       count(*) FILTER (l.exclusion_reason IS NULL) / count(*) AS share_clean,
       e.dry,
       e.red_flag_after_lap1 AS red_after_l1,
       e.green_flag_share AS green,
       e.eligible AS "elig.",
       e.scheduled_race_laps AS sched,
       e.race_laps_completed AS done,
       e.pit_data_present AS pit_data,
       e.boundaries_shifted AS shifted,
       e.boundaries_unconfirmed AS "unconf."
FROM race_eligibility e
JOIN stg_sessions s USING (session_key)
JOIN stg_meetings m ON m.meeting_key = s.meeting_key
JOIN laps_final l USING (session_key)
GROUP BY ALL
ORDER BY min(s.date_start)
