-- Scoring side (S10): candidate green-flag stops of a season's dry races, retrospective (all
-- records, final race flags). Usability is decided on the laps (pit_loss_own_laps.sql) by
-- forecast/pit_loss.stop_losses, exactly as for the history estimate (D14).
SELECT p.session_key, p.driver_number, p.in_lap, p.out_lap
FROM pit_stops p
JOIN race_eligibility e USING (session_key)
WHERE p.session_name = 'Race' AND p.season = $season AND e.dry AND p.tyre_change
  AND NOT coalesce(p.neutralised_window, false) AND NOT coalesce(p.red_flag, false)
  AND p.available_at IS NOT NULL
ORDER BY p.session_key, p.driver_number, p.in_lap;
