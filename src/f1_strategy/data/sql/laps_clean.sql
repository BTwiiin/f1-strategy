-- Primary exclusion reason, causal outlier reference and the as-observed lap context
-- (docs/evaluation.md, Lap classification). 'deleted' is applied at the checkpoint by
-- laps_as_of.sql, so base_reason holds every other reason.
-- Variables: outlier_window_s, outlier_min_reference_laps, outlier_ratio.

-- Every reason but outlier and deleted, in priority order.
CREATE TEMP TABLE lap_pre AS
SELECT *, CASE
    WHEN lap_duration IS NULL OR date_start IS NULL THEN 'no_timing'
    WHEN state_at_start = 'FINISHED' THEN 'post_finish'
    WHEN wet_conditions THEN 'wet_conditions'
    WHEN stint_number IS NULL OR compound IS NULL OR compound NOT IN ('SOFT', 'MEDIUM', 'HARD')
        THEN 'no_tyre_info'
    WHEN red_flag THEN 'red_flag'
    WHEN first_lap THEN 'first_lap'
    WHEN is_in_lap OR is_out_lap THEN 'pit_lap'
    WHEN neutralised THEN 'neutralised'
    WHEN status_unknown THEN 'status_unknown'
    WHEN double_yellow THEN 'double_yellow'
    WHEN timing_inconsistent THEN 'timing_inconsistent'
    END AS pre_reason
FROM lap_feat;

-- Causal outlier reference: laps without an earlier reason that became available within
-- the window up to and including this lap's availability (races only).
CREATE TEMP TABLE lap_ref AS
SELECT session_key, driver_number, lap_number,
       median(CASE WHEN pre_reason IS NULL THEN lap_duration END) OVER w AS ref_median,
       count(CASE WHEN pre_reason IS NULL THEN 1 END) OVER w AS ref_n
FROM lap_pre WHERE session_name = 'Race' AND row_available_at IS NOT NULL
WINDOW w AS (PARTITION BY session_key ORDER BY row_available_at
             RANGE BETWEEN to_seconds(getvariable('outlier_window_s')) PRECEDING AND CURRENT ROW);

CREATE TABLE laps_clean AS
SELECT p.session_key, p.meeting_key, p.season, p.session_name, p.driver_number,
       p.lap_number, p.date_start, p.date_end, p.lap_duration,
       p.duration_sector_1, p.duration_sector_2, p.duration_sector_3,
       p.stint_number, p.compound, p.compound_code, p.tyre_age, p.stint_lap,
       p.is_in_lap, p.is_out_lap, p.neutralised, p.red_flag, p.status_unknown,
       p.double_yellow, p.single_yellow,
       w.air_temperature, w.track_temperature, w.humidity, w.rainfall, w.wind_speed,
       epoch(p.date_start - w.date) AS weather_age_s,
       pos.position, epoch(p.date_start - pos.date) AS position_age_s,
       TRY_CAST(iv.interval AS DOUBLE) AS interval_ahead_s,
       CASE WHEN iv.date IS NULL OR iv.interval IS NULL OR iv.interval = 'null'
            THEN 'missing'
            WHEN TRY_CAST(iv.interval AS DOUBLE) IS NOT NULL THEN 'seconds'
            ELSE 'lapped' END AS interval_kind,
       TRY_CAST(iv.gap_to_leader AS DOUBLE) AS gap_to_leader_s,
       epoch(p.date_start - iv.date) AS interval_age_s,
       r.ref_median AS outlier_reference_s,
       CASE WHEN p.pre_reason IS NOT NULL THEN p.pre_reason
            WHEN r.ref_n >= getvariable('outlier_min_reference_laps')
                 AND p.lap_duration > getvariable('outlier_ratio') * r.ref_median THEN 'outlier'
            END AS base_reason,
       p.row_available_at AS available_at
FROM lap_pre p
LEFT JOIN lap_ref r USING (session_key, driver_number, lap_number)
ASOF LEFT JOIN src_weather w ON w.session_key = p.session_key AND p.date_start > w.date
ASOF LEFT JOIN src_position pos ON pos.session_key = p.session_key
    AND pos.driver_number = p.driver_number AND p.date_start > pos.date
ASOF LEFT JOIN src_intervals iv ON iv.session_key = p.session_key
    AND iv.driver_number = p.driver_number AND p.date_start > iv.date
ORDER BY p.session_key, p.driver_number, p.lap_number;
