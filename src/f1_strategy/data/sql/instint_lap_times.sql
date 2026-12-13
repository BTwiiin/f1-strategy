-- Candidate checkpoint times of the in-stint forecast (scoring side; an evaluation schedule,
-- not a forecast input): the availability of every lap of every race stint, clean or not.
SELECT session_key, driver_number, stint_number, available_at
FROM laps_clean
WHERE session_name = 'Race' AND stint_number IS NOT NULL AND available_at IS NOT NULL
ORDER BY session_key, driver_number, stint_number, available_at;
