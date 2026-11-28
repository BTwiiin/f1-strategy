-- Track status intervals (docs/evaluation.md, Lap classification). The state machine runs in
-- Python (canonical.status_intervals, canonical.yellow_intervals) and fills ts_raw; the
-- initial interval of each session starts at -infinity. Interval ends are masked by the
-- access layer until end_available_at.

CREATE TABLE track_status AS
SELECT session_key, kind, sector,
       coalesce(start_at, '-infinity'::TIMESTAMPTZ) AS start_at, end_at,
       coalesce(start_at, '-infinity'::TIMESTAMPTZ) AS available_at,
       end_at AS end_available_at
FROM ts_raw ORDER BY session_key, start_at NULLS FIRST, kind, sector;
