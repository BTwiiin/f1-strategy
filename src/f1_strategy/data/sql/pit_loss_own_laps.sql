-- Scoring side (S10): race laps of a season under the final classification (laps_final,
-- deletions as finally standing), in the pit-loss core's format (forecast/pit_loss.py).
SELECT session_key, driver_number, lap_number, stint_number, lap_duration,
       exclusion_reason IS NULL AS clean,
       lap_duration IS NOT NULL AND NOT coalesce(status_unknown, true)
           AND NOT coalesce(double_yellow, true) AS pit_lap_ok
FROM laps_final
WHERE session_name = 'Race' AND season = $season;
