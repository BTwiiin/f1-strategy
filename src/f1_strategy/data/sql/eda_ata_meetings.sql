-- Alternative tyre allocation weekends named in docs/data_quality.md (M4, N6): 2023 Hungary
-- and Italy, where qualifying compounds were prescribed per segment.
SELECT meeting_key
FROM stg_meetings
WHERE year = 2023 AND (meeting_name LIKE 'Hungarian%' OR meeting_name LIKE 'Italian%');
