-- Sprint weekends (M4, N6): meetings without a second practice session (FP1 only).
SELECT meeting_key
FROM stg_sessions
GROUP BY meeting_key
HAVING count(*) FILTER (WHERE session_name = 'Practice 2') = 0;
