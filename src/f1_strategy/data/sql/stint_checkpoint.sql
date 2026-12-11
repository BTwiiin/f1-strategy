-- Checkpoint and scope of a stint-tool origin (scoring side; nothing here is a forecast input):
-- the driver's laps in the race, the start time of lap $l (t0, as in forecast_origin_frame.sql)
-- and the race's final dry flag.
SELECT
    (SELECT count(*) FROM laps_clean WHERE session_key = $s AND driver_number = $d) AS driver_laps,
    (SELECT date_start FROM laps_clean
     WHERE session_key = $s AND driver_number = $d AND lap_number = $l) AS t0,
    (SELECT dry FROM race_eligibility WHERE session_key = $s) AS dry;
