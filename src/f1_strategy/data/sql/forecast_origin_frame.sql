-- Scoring frame of T1 origins (docs/forecasting.md): stint k >= 2 of a race on a dry compound
-- with a confirmed boundary, and t0 = date_start of its out-lap. Retrospective enumeration of
-- which origins exist; no column here is a forecast input. Population filters that depend on
-- the finished race (dry, strategy eligibility) are applied at scoring time.
SELECT s.season, s.session_key, s.driver_number, s.stint_number, l.date_start AS t0
FROM stints_clean s
JOIN laps_clean l
    ON l.session_key = s.session_key AND l.driver_number = s.driver_number
   AND l.lap_number = s.lap_start
WHERE s.session_name = 'Race' AND s.stint_number >= 2
  AND s.compound IN ('SOFT', 'MEDIUM', 'HARD')
  AND s.boundary_source IN ('pit_out', 'shifted')
  AND l.date_start IS NOT NULL
ORDER BY s.session_key, s.driver_number, s.stint_number;
