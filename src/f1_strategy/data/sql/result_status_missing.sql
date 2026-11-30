-- Drivers of dry races without a complete result status: no result row, or a NULL DNF, DNS
-- or DSQ flag. Scoring refuses such data instead of classifying the final stints as
-- retirements (stint_ends). Needs the result_status view (canonical.create_result_status).
CREATE OR REPLACE TEMP VIEW result_status_missing AS
SELECT d.session_key, d.driver_number
FROM (SELECT DISTINCT s.session_key, s.driver_number
      FROM stints_clean s
      JOIN race_eligibility e USING (session_key)
      WHERE s.session_name = 'Race' AND e.dry) d
LEFT JOIN result_status r USING (session_key, driver_number)
WHERE r.session_key IS NULL OR r.dnf IS NULL OR r.dns IS NULL OR r.dsq IS NULL;
