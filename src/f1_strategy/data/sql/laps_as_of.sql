-- laps_clean as known at the checkpoint $t: rows available before it, with lap deletions and
-- reinstatements applied only from their own timestamps (the latest event before $t wins).

WITH deletion_state AS (
    SELECT session_key, driver_number, lap_number,
           last(action ORDER BY event_at, action) AS last_action
    FROM lap_deletions
    WHERE event_at < $t AND lap_number IS NOT NULL
    GROUP BY ALL
)
SELECT l.* EXCLUDE (base_reason, available_at),
       coalesce(l.base_reason,
                CASE WHEN d.last_action = 'deleted' THEN 'deleted' END) AS exclusion_reason,
       l.available_at
FROM laps_clean l
LEFT JOIN deletion_state d USING (session_key, driver_number, lap_number)
WHERE l.available_at < $t
