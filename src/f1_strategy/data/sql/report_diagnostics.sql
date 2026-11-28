-- Diagnostics table of the lap coverage report: one (item, value) row per diagnostic.
-- Needs the report working tables (report_setup.sql).

WITH
race_neutralised AS (
    -- Neutralised race laps relative to the clean median lap time of their race.
    SELECT l.lap_duration / med.m AS ratio,
           (SELECT string_agg(DISTINCT t.kind, '+' ORDER BY t.kind)
            FROM track_status t
            WHERE t.session_key = l.session_key AND t.kind IN ('SC', 'VSC')
              AND t.start_at < l.date_end
              AND (t.end_at IS NULL OR t.end_at > l.date_start)) AS kinds
    FROM race_laps l
    JOIN (SELECT session_key, median(lap_duration) AS m
          FROM race_laps WHERE exclusion_reason IS NULL GROUP BY 1) med USING (session_key)
    WHERE l.exclusion_reason = 'neutralised'
),
race_states AS (
    SELECT t.session_key, t.kind, t.start_at,
           lead(t.kind) OVER (PARTITION BY t.session_key ORDER BY t.start_at) AS next_kind
    FROM track_status t JOIN stg_sessions s USING (session_key)
    WHERE s.session_name = 'Race' AND t.sector IS NULL
      AND t.kind NOT IN ('YELLOW', 'DOUBLE_YELLOW')
),
race_deployments AS (
    SELECT c.session_key, c.date
    FROM stg_race_control c JOIN stg_sessions s USING (session_key)
    WHERE s.session_name = 'Race'
      AND c.message IN ('SAFETY CAR DEPLOYED', 'VIRTUAL SAFETY CAR DEPLOYED')
),
clean_race_laps AS (
    SELECT * FROM race_laps WHERE exclusion_reason IS NULL
),
races AS (
    SELECT e.*, s.year, m.meeting_name
    FROM race_eligibility e
    JOIN stg_sessions s USING (session_key)
    JOIN stg_meetings m ON m.meeting_key = s.meeting_key
)
SELECT item, value FROM (
    SELECT 1 AS n, 'laps never available (no reconstructable availability)' AS item,
           (SELECT count(*) FROM laps_clean WHERE available_at IS NULL)::VARCHAR AS value

    UNION ALL
    SELECT 2, 'race stint boundaries by source',
           (SELECT string_agg(boundary_source || ': ' || n, ', ' ORDER BY boundary_source)
            FROM (SELECT boundary_source, count(*) AS n FROM stints_clean
                  WHERE session_name = 'Race' GROUP BY 1))

    UNION ALL
    SELECT 3, 'race pit records whose in-lap is not flagged as an in-lap',
           (SELECT count(*)
            FROM stg_pit p
            JOIN laps_clean l ON l.session_key = p.session_key
             AND l.driver_number = p.driver_number AND l.lap_number = p.lap_number
            WHERE l.session_name = 'Race' AND NOT l.is_in_lap)::VARCHAR

    UNION ALL
    SELECT 4, 'race stops without tyre change (pit records or pit-out laps only)',
           (SELECT count(*) FROM pit_stops
            WHERE session_name = 'Race' AND NOT tyre_change AND NOT red_flag)::VARCHAR

    UNION ALL
    SELECT 5, 'neutralised race laps: n and median ratio to the race''s clean median',
           (SELECT string_agg(format('{}: {}, {:.2f}', kinds, n, med), '; ' ORDER BY kinds)
            FROM (SELECT kinds, count(*) AS n, median(ratio) AS med
                  FROM race_neutralised GROUP BY 1))

    UNION ALL
    SELECT 6, 'race SC/VSC deployment messages',
           (SELECT string_agg(outcome || ': ' || n, ', ' ORDER BY outcome)
            FROM (SELECT CASE WHEN EXISTS (
                                  SELECT 1 FROM race_states st
                                  WHERE st.session_key = d.session_key
                                    AND st.kind IN ('SC', 'VSC') AND st.start_at = d.date)
                              THEN 'opened a period' ELSE 'during an ongoing period'
                         END AS outcome,
                         count(*) AS n
                  FROM race_deployments d GROUP BY 1))

    UNION ALL
    SELECT 7, 'race SC/VSC periods by how they ended (next state)',
           (SELECT string_agg(kind || ' ended by ' || ended_by || ': ' || n, '; '
                              ORDER BY kind, ended_by)
            FROM (SELECT kind,
                         CASE next_kind
                             WHEN 'GREEN' THEN 'track clear'
                             WHEN 'SC' THEN 'safety car'
                             WHEN 'RED' THEN 'red flag'
                             WHEN 'FINISHED' THEN 'chequered flag'
                             WHEN 'UNKNOWN' THEN 'conflict'
                             ELSE 'open at session end'
                         END AS ended_by,
                         count(*) AS n
                  FROM race_states WHERE kind IN ('SC', 'VSC') GROUP BY ALL))

    UNION ALL
    SELECT 8, 'clean race laps overlapping a single yellow',
           (SELECT count(*) FROM clean_race_laps WHERE single_yellow)::VARCHAR

    UNION ALL
    SELECT 9, 'clean race laps: weather sample age p50 / p99 / max (s); missing',
           (SELECT format('{:.0f} / {:.0f} / {:.0f}; {}',
                          median(weather_age_s), quantile_cont(weather_age_s, 0.99),
                          max(weather_age_s), count(*) FILTER (weather_age_s IS NULL))
            FROM clean_race_laps)

    UNION ALL
    SELECT 10, 'clean race laps: interval kind',
           (SELECT string_agg(interval_kind || ': ' || n, ', ' ORDER BY interval_kind)
            FROM (SELECT interval_kind, count(*) AS n FROM clean_race_laps GROUP BY 1))

    UNION ALL
    SELECT 11, 'deletion/reinstatement messages (all sessions): resolved / unresolved',
           (SELECT count(lap_number) || ' / ' || (count(*) - count(lap_number))
            FROM lap_deletions)

    UNION ALL
    SELECT 12, 'scheduled vs completed race laps (mismatches)',
           coalesce((SELECT string_agg(format('{} {}: {} vs {}', year, meeting_name,
                                              scheduled_race_laps, race_laps_completed),
                                       '; ' ORDER BY year, meeting_name)
                     FROM races
                     WHERE scheduled_race_laps IS DISTINCT FROM race_laps_completed), 'none')

    UNION ALL
    SELECT 13, 'unresolved race deletion messages',
           coalesce((SELECT string_agg(format('{} {}: {}', s.year, m.meeting_name, d.message),
                                       '; ' ORDER BY d.event_at)
                     FROM lap_deletions d
                     JOIN stg_sessions s USING (session_key)
                     JOIN stg_meetings m ON m.meeting_key = s.meeting_key
                     WHERE s.session_name = 'Race' AND d.lap_number IS NULL), 'none')
)
ORDER BY n
