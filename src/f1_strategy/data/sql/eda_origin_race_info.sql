-- Current-race information at each T1 origin (H9, D12): clean laps by other drivers on the
-- fitted compound that are known at t0 (available before t0, deletions in force at t0, as in
-- laps_as_of). Origins as in report_setup (stint >= 2 of a dry race, confirmed boundary).
-- Needs eda_stints.

WITH origins AS (
    SELECT s.season, s.session_key, s.driver_number, s.stint_number, s.compound_code,
           s.eligible, s.laps_remaining_at_start, o.date_start AS t0
    FROM eda_stints s
    JOIN laps_clean o
        ON o.session_key = s.session_key AND o.driver_number = s.driver_number
       AND o.lap_number = s.lap_start
    WHERE s.dry AND s.stint_index >= 2 AND s.boundary_source IN ('pit_out', 'shifted')
      AND s.compound IN ('SOFT', 'MEDIUM', 'HARD')
),
known AS (
    SELECT o.session_key, o.driver_number, o.stint_number, b.driver_number AS other,
           b.stint_number AS other_stint
    FROM origins o
    JOIN laps_clean b
        ON b.session_key = o.session_key AND b.driver_number <> o.driver_number
       AND b.compound_code = o.compound_code AND b.base_reason IS NULL
       AND b.available_at < o.t0
    WHERE coalesce((SELECT last(d.action ORDER BY d.event_at, d.action)
                    FROM lap_deletions d
                    WHERE d.session_key = b.session_key AND d.driver_number = b.driver_number
                      AND d.lap_number = b.lap_number AND d.event_at < o.t0), '') <> 'deleted'
)
SELECT o.*,
       count(k.other) AS other_laps,
       count(DISTINCT k.other) AS other_drivers,
       count(k.other) FILTER (WHERE k.other_stint = 1) AS other_laps_first_stint
FROM origins o
LEFT JOIN known k USING (session_key, driver_number, stint_number)
GROUP BY ALL
ORDER BY o.session_key, o.driver_number, o.stint_number;
