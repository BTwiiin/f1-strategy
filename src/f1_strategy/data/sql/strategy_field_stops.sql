-- Field check of the 2024 strategy comparison (scoring only; after-race data, never a forecast
-- input). Per race of the season: dryness, whether the race enters the check (dry, no red flag
-- after lap 1, green-flag lap share >= $min_green_share) and, per classified finisher (no DNF,
-- DNS or DSQ), the number of tyre-changing race stops. Needs the result_status view.
SELECT e.session_key, e.dry,
       coalesce(e.dry AND NOT e.red_flag_after_lap1
                AND e.green_flag_share >= $min_green_share, false) AS checked,
       r.driver_number,
       (SELECT count(*) FROM pit_stops p
        WHERE p.session_key = e.session_key AND p.driver_number = r.driver_number
          AND p.session_name = 'Race' AND p.tyre_change) AS stops
FROM race_eligibility e
LEFT JOIN result_status r
  ON r.session_key = e.session_key
 AND NOT (coalesce(r.dnf, false) OR coalesce(r.dns, false) OR coalesce(r.dsq, false))
WHERE e.season = $season
ORDER BY e.session_key, r.driver_number;
