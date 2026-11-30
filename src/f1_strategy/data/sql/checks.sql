-- M3 data checks: one row per check with its number of violations (all must be zero).
-- Needs the laps_final and result_status_missing views. Variable: reasons (the allowed
-- exclusion reasons).

SELECT "check", violations FROM (
    SELECT 1 AS n, 'lap rows differ from source laps' AS "check",
           abs((SELECT count(*) FROM laps_clean) - (SELECT count(*) FROM stg_laps)) AS violations

    UNION ALL
    SELECT 2, 'duplicate lap keys',
           (SELECT count(*) - count(DISTINCT (session_key, driver_number, lap_number))
            FROM laps_clean)

    UNION ALL
    SELECT 3, 'unknown exclusion reason',
           (SELECT count(*) FROM laps_final
            WHERE exclusion_reason IS NOT NULL
              AND NOT list_contains(getvariable('reasons'), exclusion_reason))

    UNION ALL
    SELECT 4, 'clean lap without slick compound, tyre age, stint lap or timing',
           (SELECT count(*) FROM laps_final
            WHERE exclusion_reason IS NULL
              AND (compound IS NULL OR compound NOT IN ('SOFT', 'MEDIUM', 'HARD')
                   OR tyre_age IS NULL OR tyre_age < 1
                   OR stint_lap IS NULL OR stint_lap < 1
                   OR lap_duration IS NULL OR date_end IS NULL))

    UNION ALL
    SELECT 5, 'clean lap without compound designation',
           (SELECT count(*) FROM laps_final
            WHERE exclusion_reason IS NULL AND compound_code IS NULL)

    UNION ALL
    SELECT 6, 'race without tyre nomination',
           (SELECT count(*) FROM stg_sessions s
            WHERE s.session_name = 'Race' AND NOT s.is_cancelled
              AND (SELECT count(*) FROM ref_tyre_nomination n
                   WHERE n.meeting_key = s.meeting_key) <> 3)

    UNION ALL
    SELECT 7, 'race without eligibility row',
           (SELECT count(*)
            FROM (SELECT DISTINCT session_key FROM laps_clean WHERE session_name = 'Race')
            WHERE session_key NOT IN (SELECT session_key FROM race_eligibility))

    UNION ALL
    SELECT 8, 'race stints not contiguous (non-empty, in lap order)',
           (SELECT count(*)
            FROM (SELECT lap_start,
                         lag(lap_end) OVER (PARTITION BY session_key, driver_number
                                            ORDER BY lap_start) AS prev_end
                  FROM stints_clean
                  WHERE session_name = 'Race' AND lap_end >= lap_start)
            WHERE prev_end IS NOT NULL AND lap_start <> prev_end + 1)

    UNION ALL
    SELECT 9, 'tyre age not +1 per lap within a stint',
           (SELECT count(*)
            FROM (SELECT tyre_age - lag(tyre_age) OVER w AS d_age,
                         lap_number - lag(lap_number) OVER w AS d_lap
                  FROM laps_clean
                  WHERE stint_number IS NOT NULL
                  WINDOW w AS (PARTITION BY session_key, driver_number, stint_number
                               ORDER BY lap_number))
            WHERE d_age IS NOT NULL AND d_age <> d_lap)

    UNION ALL
    SELECT 10, 'first stint lap age differs from tyre_age_at_start + 1',
           (SELECT count(*)
            FROM laps_clean l
            JOIN stints_clean s USING (session_key, driver_number, stint_number)
            WHERE l.lap_number = s.lap_start AND l.tyre_age <> s.tyre_age_at_start + 1)

    UNION ALL
    SELECT 11, 'timed dry-race lap without stint',
           (SELECT count(*)
            FROM laps_final l JOIN race_eligibility e USING (session_key)
            WHERE e.dry AND l.lap_duration IS NOT NULL AND l.stint_number IS NULL
              AND l.exclusion_reason NOT IN ('post_finish', 'no_timing'))

    UNION ALL
    SELECT 12, 'context sample not strictly before lap start',
           (SELECT count(*) FROM laps_clean
            WHERE weather_age_s <= 0 OR position_age_s <= 0 OR interval_age_s <= 0)

    UNION ALL
    SELECT 13, 'SC/VSC deployment leaving the track green (state-machine consistency)',
           (SELECT count(*)
            FROM stg_race_control c
            WHERE c.message IN ('SAFETY CAR DEPLOYED', 'VIRTUAL SAFETY CAR DEPLOYED')
              AND EXISTS (SELECT 1 FROM track_status t
                          WHERE t.session_key = c.session_key AND t.kind = 'GREEN'
                            AND t.start_at <= c.date
                            AND (t.end_at IS NULL OR t.end_at > c.date)))

    UNION ALL
    SELECT 14, 'dry-race driver without result status (DNF, DNS and DSQ flags)',
           (SELECT count(*) FROM result_status_missing)
)
ORDER BY n;
