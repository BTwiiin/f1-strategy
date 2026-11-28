-- Retrospective race-level eligibility (docs/evaluation.md, Eligibility), fixed at the
-- chequered flag: every input is restricted to records known by the first finish event, and
-- the row becomes available once the leader laps it counts are classified. Later records
-- (cool-down laps, results) cannot change it.
-- Variables: min_green_flag_lap_share, gate_min_green_flag_lap_share.

CREATE TABLE race_eligibility AS
WITH r AS (
    SELECT s.session_key, s.meeting_key, s.year AS season,
           (SELECT min(e.event_at) FROM status_events e
            WHERE e.session_key = s.session_key AND e.event = 'FINISH') AS finish_at
    FROM stg_sessions s
    WHERE s.session_name = 'Race' AND s.session_key IN (SELECT session_key FROM lap_base)
),
leader AS (
    -- First car to start the lap; ties (all cars share the lap-1 start) go to the
    -- earlier lap end, then the lower car number.
    SELECT l.session_key, l.lap_number,
           first(l.driver_number ORDER BY l.t_begin, l.date_end NULLS LAST,
                 l.driver_number) AS driver_number
    FROM lap_base l JOIN r USING (session_key)
    WHERE l.t_begin < r.finish_at
    GROUP BY ALL
),
leader_laps AS (
    SELECT d.session_key, d.lap_number, f.row_available_at,
           f.date_end IS NOT NULL AND NOT (f.neutralised OR f.red_flag OR f.status_unknown)
               AS green
    FROM leader d JOIN lap_feat f USING (session_key, driver_number, lap_number)
),
agg AS (
    SELECT session_key,
           max(lap_number) AS race_laps_completed,
           count(*) FILTER (green) AS green_laps,
           bool_or(row_available_at IS NULL) AS undecided,
           max(row_available_at) AS decided_at
    FROM leader_laps
    GROUP BY 1
),
base AS (
    SELECT r.session_key, r.meeting_key, r.season,
           n.race_laps AS scheduled_race_laps,
           a.race_laps_completed,
           NOT EXISTS (
               SELECT 1 FROM src_stints x
               WHERE x.session_key = r.session_key
                 AND x.compound IN ('INTERMEDIATE', 'WET') AND x.available_at < r.finish_at
           ) AS dry,
           EXISTS (
               SELECT 1 FROM src_race_control c
               WHERE c.session_key = r.session_key
                 AND c.flag = 'RED' AND c.lap_number >= 2 AND c.date < r.finish_at
           ) AS red_flag_after_lap1,
           a.green_laps / nullif(a.race_laps_completed, 0) AS green_flag_share,
           EXISTS (
               SELECT 1 FROM src_pit p
               WHERE p.session_key = r.session_key AND p.available_at < r.finish_at
           ) AS pit_data_present,
           (SELECT count(*) FROM stints_clean b
            WHERE b.session_key = r.session_key AND b.boundary_source = 'shifted'
              AND b.available_at < r.finish_at) AS boundaries_shifted,
           (SELECT count(*) FROM stints_clean b
            WHERE b.session_key = r.session_key AND b.boundary_source = 'openf1'
              AND b.available_at < r.finish_at) AS boundaries_unconfirmed,
           CASE WHEN r.finish_at IS NOT NULL AND NOT a.undecided
                THEN greatest(r.finish_at, a.decided_at) END AS available_at
    FROM r
    LEFT JOIN agg a USING (session_key)
    LEFT JOIN ref_event_rules n ON n.meeting_key = r.meeting_key
)
SELECT *,
       dry AND NOT red_flag_after_lap1
           AND coalesce(green_flag_share >= getvariable('min_green_flag_lap_share'), false)
           AS eligible,
       dry AND NOT red_flag_after_lap1
           AND coalesce(green_flag_share >= getvariable('gate_min_green_flag_lap_share'), false)
           AS gate_eligible
FROM base
ORDER BY session_key;
