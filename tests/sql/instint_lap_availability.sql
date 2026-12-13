-- Availability of every lap of one stint, for the in-stint L1-style check.
SELECT stint_lap, available_at
FROM laps_clean
WHERE session_key = $s AND driver_number = $d AND stint_number = $k;
