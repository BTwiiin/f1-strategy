-- Per-lap timing with the next lap and the finish that bounds next-lap dependencies.
-- A lap's in-lap status and timing consistency depend on the following lap. That lap is used
-- only if it starts before the first finish event after this lap started; otherwise the
-- finish decides (laps after the chequered flag never change earlier classifications).
-- next_dec is when that dependency is resolved; NULL means it cannot be resolved.

CREATE TEMP TABLE lap_base AS
WITH l AS (
    SELECT l.*, s.session_name, s.year AS season,
           l.date_start + to_microseconds(CAST(l.lap_duration * 1e6 AS BIGINT)) AS date_end,
           coalesce(l.is_pit_out_lap, false) AS pit_out,
           lead(l.lap_number) OVER w AS next_lap,
           lead(l.date_start) OVER w AS next_start,
           coalesce(lead(l.is_pit_out_lap) OVER w, false) AS next_pit_out,
           coalesce(l.date_start, lead(l.date_start) OVER w) AS t_begin
    FROM src_laps l JOIN stg_sessions s ON s.session_key = l.session_key
    WINDOW w AS (PARTITION BY l.session_key, l.driver_number ORDER BY l.lap_number)),
f AS (
    SELECT l.*, (SELECT min(e.event_at) FROM status_events e
                 WHERE e.session_key = l.session_key AND e.event = 'FINISH'
                   AND e.event_at > l.t_begin) AS finish_after
    FROM l)
SELECT f.*,
       next_start IS NOT NULL
           AND next_start < coalesce(finish_after, 'infinity'::TIMESTAMPTZ) AS next_ok,
       CASE WHEN next_start IS NOT NULL
                 AND next_start < coalesce(finish_after, 'infinity'::TIMESTAMPTZ)
            THEN next_start ELSE finish_after END AS next_dec
FROM f;
