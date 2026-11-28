-- Pit records known at time t: those whose pit exit (M2 availability) has passed.
-- Variables: t, sessions.

CREATE TABLE raw_pit AS
SELECT p.*
FROM src.raw_pit p
WHERE list_contains(getvariable('sessions'), p.session_key)
  AND EXISTS (SELECT 1 FROM src.stg_pit s
              WHERE s.session_key = p.session_key AND s.driver_number = p.driver_number
                AND s.lap_number = p.lap_number AND s.date = p.date
                AND s.available_at < getvariable('t'));
