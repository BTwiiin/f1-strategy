-- Fitted set of a T1 origin: stint $k of driver $d, whose record is available by the out-lap
-- start $t (= t0; normally exactly at t0). docs/forecasting.md adds the fitted compound and
-- initial tyre age to the information set at t0; nothing else of the stint is read.
SELECT stint_number, lap_start, compound, compound_code, tyre_age_at_start
FROM stints_clean
WHERE session_key = $s AND driver_number = $d AND stint_number = $k AND available_at <= $t;
