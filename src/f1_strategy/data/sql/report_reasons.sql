-- Primary exclusion reasons by session type. Variable: reasons (priority order).
PIVOT (
    SELECT CASE WHEN session_name LIKE 'Practice%' THEN 'Practice' ELSE session_name END
               AS session,
           coalesce(exclusion_reason, 'clean') AS reason
    FROM laps_final
)
ON session IN ('Race', 'Qualifying', 'Practice')
USING count(*)
GROUP BY reason
ORDER BY list_position(list_prepend('clean', getvariable('reasons')), reason)
