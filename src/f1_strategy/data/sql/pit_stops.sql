-- One row per stop, keyed by in-lap, from stint boundaries, OpenF1 continuations (same set,
-- stints_clean), pit-out laps and pit records.
-- Every source is known by the end of the out-lap (pit exit happens during it), so the row is
-- available once the out-lap's own status is decided, or later if a pit record says so.

CREATE TABLE pit_stops AS
WITH src AS (
    SELECT session_key, driver_number, lap_start - 1 AS in_lap, 'stint' AS source,
           NULL::DOUBLE AS lane_duration, NULL::DOUBLE AS stop_duration,
           available_at AS event_at
    FROM stints_clean WHERE stint_number > 1
    UNION ALL
    -- A passage OpenF1 recorded as a stint on the same set (stints_clean): not a tyre change,
    -- decided when that record is.
    SELECT session_key, driver_number, lap_start - 1, 'continuation', NULL, NULL, decided_at
    FROM stint_bounds WHERE continuation
    UNION ALL
    SELECT session_key, driver_number, lap_number - 1, 'pit_out', NULL, NULL, t_begin
    FROM lap_base WHERE pit_out AND lap_number > 1
    UNION ALL
    SELECT session_key, driver_number, lap_number, 'pit_record', lane_duration,
           stop_duration, available_at
    FROM src_pit),
g AS (
    SELECT session_key, driver_number, in_lap,
           list(DISTINCT source ORDER BY source) AS sources,
           max(lane_duration) AS lane_duration, max(stop_duration) AS stop_duration,
           bool_or(event_at IS NULL) AS any_null, max(event_at) AS event_at
    FROM src GROUP BY ALL)
SELECT g.session_key, s.meeting_key, s.year AS season, s.session_name, g.driver_number,
       g.in_lap, g.in_lap + 1 AS out_lap, list_contains(g.sources, 'stint') AS tyre_change,
       b.compound AS compound_before, a.compound AS compound_after, g.sources,
       g.lane_duration, g.stop_duration,
       coalesce(fi.neutralised OR fo.neutralised, false) AS neutralised_window,
       coalesce(fi.red_flag OR fo.red_flag, false) AS red_flag,
       CASE WHEN g.any_null OR fo.row_available_at IS NULL THEN NULL
            ELSE greatest(g.event_at, fo.row_available_at) END AS available_at
FROM g JOIN stg_sessions s ON s.session_key = g.session_key
LEFT JOIN lap_feat fi ON fi.session_key = g.session_key
    AND fi.driver_number = g.driver_number AND fi.lap_number = g.in_lap
LEFT JOIN lap_feat fo ON fo.session_key = g.session_key
    AND fo.driver_number = g.driver_number AND fo.lap_number = g.in_lap + 1
LEFT JOIN stints_clean b ON b.session_key = g.session_key
    AND b.driver_number = g.driver_number AND g.in_lap BETWEEN b.lap_start AND b.lap_end
LEFT JOIN stints_clean a ON a.session_key = g.session_key
    AND a.driver_number = g.driver_number AND a.lap_start = g.in_lap + 1
WHERE g.in_lap >= 1
ORDER BY g.session_key, g.driver_number, g.in_lap;
