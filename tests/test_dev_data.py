"""M3 checks on the local development database (2023-2024). Skipped when it is absent."""

from datetime import timedelta

import duckdb
import pytest
from prefix import truncated_build, views

from f1_strategy import config
from f1_strategy.data import quality

DB_DIR = config.CONFIG_DIR.parent / config.load("data")["db_dir"]
DB = DB_DIR / "dev.duckdb"
DEV = [2023, 2024]


def _has_m3() -> bool:
    if not DB.exists():
        return False
    con = duckdb.connect(str(DB), read_only=True)
    try:
        return bool(
            con.sql("SELECT 1 FROM duckdb_tables() WHERE table_name = 'laps_clean'").fetchall()
        )
    finally:
        con.close()


pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not _has_m3(), reason="development database with M3 tables not built"),
]

# Melbourne 2023 (red flags, shifted boundaries), Monza 2023 (missing lap), Monaco 2023 (wet
# transition, shifted), Japan 2024 (red flag on lap 1), Qatar 2024 (VSC upgraded to SC).
RACES = [7787, 9157, 9094, 9496, 9655]


def _cutoffs(session_key: int) -> list:
    con = duckdb.connect(str(DB), read_only=True)
    try:
        con.sql("SET TimeZone = 'UTC'")
        start, finish = con.sql(
            "SELECT min(start_at) FILTER (kind = 'GREEN'), "
            "min(start_at) FILTER (kind = 'FINISHED') "
            f"FROM track_status WHERE session_key = {session_key} AND start_at > '-infinity'"
        ).fetchall()[0]
        events = [
            r[0]
            for r in con.sql(
                "SELECT min(start_at) FROM track_status WHERE session_key = "
                f"{session_key} AND kind IN ('SC', 'VSC', 'RED', 'DOUBLE_YELLOW') GROUP BY kind"
            ).fetchall()
        ]
        out_lap = con.sql(
            "SELECT min(l.date_start) FROM stints_clean s JOIN laps_clean l USING "
            "(session_key, driver_number) WHERE l.lap_number = s.lap_start AND s.stint_number = 2 "
            f"AND s.session_key = {session_key}"
        ).fetchall()[0][0]
    finally:
        con.close()
    span = finish - start
    cut = [start + span * f for f in (0.25, 0.5, 0.75)]
    cut += [e + timedelta(seconds=30) for e in events]
    cut += [out_lap, out_lap + timedelta(microseconds=1)]  # exact forecast timestamp t0
    cut += [finish + timedelta(seconds=1), finish + timedelta(minutes=5)]
    return cut


def test_data_checks_pass():
    failed = {k: v for k, v in quality.checks(DB).items() if v}
    assert failed == {}


@pytest.mark.parametrize("session_key", RACES)
def test_prefix_invariance_on_real_races(session_key, tmp_path):
    for i, t in enumerate(_cutoffs(session_key)):
        trunc = truncated_build(DB, tmp_path / str(i), t, [session_key], allowed_seasons=DEV)
        full, part = (
            views(DB_DIR, t, [session_key], DEV),
            views(trunc.parent, t, [session_key], DEV),
        )
        assert full == part, (session_key, t)


def test_shifted_boundaries_start_on_the_pit_out_lap():
    con = duckdb.connect(str(DB), read_only=True)
    try:
        rows = con.sql("""
            SELECT count(*), count(*) FILTER (l.is_pit_out_lap),
                   count(*) FILTER (c.tyre_age = s.tyre_age_at_start + 1)
            FROM stints_clean s
            JOIN stg_laps l ON l.session_key = s.session_key AND l.driver_number = s.driver_number
                AND l.lap_number = s.lap_start
            JOIN laps_clean c ON c.session_key = s.session_key
                AND c.driver_number = s.driver_number AND c.lap_number = s.lap_start
            WHERE s.boundary_source = 'shifted' AND s.session_name = 'Race'
              AND s.lap_end >= s.lap_start""").fetchall()[0]
    finally:
        con.close()
    n, pit_out, age = rows
    assert n > 0 and pit_out == n and age == n


def test_unresolved_race_deletions_carry_no_lap_reference():
    con = duckdb.connect(str(DB), read_only=True)
    try:
        bad = con.sql(r"""
            SELECT d.message FROM lap_deletions d JOIN stg_sessions s USING (session_key)
            WHERE s.session_name = 'Race' AND d.lap_number IS NULL
              AND (regexp_matches(d.message, ' LAP \d+') OR regexp_matches(d.message, 'TIME \d+:'))
            """).fetchall()
    finally:
        con.close()
    assert bad == []


def test_fitted_stint_is_known_exactly_at_the_origin():
    """At t0 (out-lap start) the fitted stint and the previous stint's end become available;
    the strict rule hides them at t0, and forecasting.md adds compound and initial age."""
    con = duckdb.connect(str(DB), read_only=True)
    try:
        n, new_at_t0, prev_end_at_t0 = con.sql("""
            SELECT count(*), count(*) FILTER (s.available_at = l.date_start),
                   count(*) FILTER (p.end_available_at = l.date_start)
            FROM stints_clean s
            JOIN laps_clean l ON l.session_key = s.session_key
                AND l.driver_number = s.driver_number AND l.lap_number = s.lap_start
            JOIN stints_clean p ON p.session_key = s.session_key
                AND p.driver_number = s.driver_number AND p.stint_number = s.stint_number - 1
            WHERE s.session_name = 'Race' AND s.boundary_source IN ('pit_out', 'shifted')
            """).fetchall()[0]
    finally:
        con.close()
    assert n > 0 and new_at_t0 == n and prev_end_at_t0 == n


def test_restart_lap_after_lap1_red_flag_is_excluded():
    """OpenF1 restamps lap 1 with the restart time at Japan 2024 and Monaco 2024; the restart
    lap (Japan lap 3, Monaco lap 2) is still first_lap (data_quality.md)."""
    con = duckdb.connect(str(DB), read_only=True)
    try:
        rows = con.sql("""
            SELECT session_key, count(*), count(*) FILTER (base_reason = 'first_lap')
            FROM laps_clean WHERE lap_duration IS NOT NULL
              AND ((session_key = 9496 AND lap_number = 3)
                   OR (session_key = 9523 AND lap_number = 2))
            GROUP BY 1 ORDER BY 1
            """).fetchall()
    finally:
        con.close()
    assert rows == [(9496, 17, 17), (9523, 16, 16)]
