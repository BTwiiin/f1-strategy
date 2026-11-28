-- Retrospective view of every lap (including laps never available to a forecast), with
-- deletions as finally standing. Used for coverage and scoring only, never for forecasts.

CREATE OR REPLACE TEMP VIEW laps_final AS
WITH deletion_state AS (
    SELECT session_key, driver_number, lap_number,
           last(action ORDER BY event_at, action) AS last_action
    FROM lap_deletions
    WHERE lap_number IS NOT NULL
    GROUP BY ALL
)
SELECT l.*,
       coalesce(l.base_reason,
                CASE WHEN d.last_action = 'deleted' THEN 'deleted' END) AS exclusion_reason
FROM laps_clean l
LEFT JOIN deletion_state d USING (session_key, driver_number, lap_number);
