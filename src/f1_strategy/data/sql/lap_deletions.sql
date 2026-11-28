-- Lap deletion and reinstatement events from race control. Driver, lap number and lap time
-- appear only in the message text; a lap is matched by number, or by its time to the
-- millisecond among laps already available when the message was issued.

CREATE TABLE lap_deletions AS
WITH m AS (
    SELECT session_key, date AS event_at, message,
           TRY_CAST(nullif(regexp_extract(message, '^CAR (\d+) ', 1), '') AS BIGINT)
               AS driver_number,
           TRY_CAST(nullif(regexp_extract(message, ' LAP (\d+)', 1), '') AS BIGINT)
               AS lap_ref,
           TRY_CAST(nullif(regexp_extract(message, 'TIME (\d+):', 1), '') AS BIGINT) * 60
             + TRY_CAST(nullif(regexp_extract(message, 'TIME \d+:(\d+\.\d+)', 1), '')
                        AS DOUBLE) AS time_ref,
           CASE WHEN message LIKE '%REINSTATED%' THEN 'reinstated' ELSE 'deleted' END
               AS action
    FROM src_race_control
    WHERE date IS NOT NULL AND (message LIKE '%DELETED%' OR message LIKE '%REINSTATED%'))
SELECT m.session_key, m.driver_number,
       coalesce(m.lap_ref, (
           SELECT CASE WHEN count(*) = 1 THEN min(l.lap_number) END FROM lap_base l
           WHERE l.session_key = m.session_key AND l.driver_number = m.driver_number
             AND abs(l.lap_duration - m.time_ref) < 0.0005 AND l.available_at < m.event_at
       )) AS lap_number,
       m.action, m.event_at, m.message, m.event_at AS available_at
FROM m ORDER BY session_key, event_at, message;
