"""M3 checks on the local development database (2023-2024). Skipped when it is absent."""

import shutil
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


def test_pit_passages_on_the_same_set_are_not_stints():
    """Qatar 2024 driver 44: a new HARD set at in-lap 34, then the safety car through the pit
    lane (in-laps 35, 36) and a drive-through (in-lap 47) on that set: one stint from lap 35
    to the end (data_quality.md). No race has a continuing same-compound stint left."""
    con = duckdb.connect(str(DB), read_only=True)
    try:
        stints = con.sql("""
            SELECT stint_number, lap_start, lap_end, compound, tyre_age_at_start
            FROM stints_clean WHERE session_key = 9655 AND driver_number = 44
            ORDER BY stint_number""").fetchall()
        last = con.sql("""SELECT max(lap_number) FROM laps_clean
                          WHERE session_key = 9655 AND driver_number = 44""").fetchall()[0][0]
        stops = con.sql("""
            SELECT in_lap, tyre_change FROM pit_stops
            WHERE session_key = 9655 AND driver_number = 44 ORDER BY in_lap""").fetchall()
        left = con.sql("""
            WITH p AS (SELECT *, lag(compound) OVER w AS pc, lag(tyre_age_at_start) OVER w AS pa,
                              lag(openf1_lap_start) OVER w AS ps
                       FROM stints_clean WHERE session_name = 'Race'
                       WINDOW w AS (PARTITION BY session_key, driver_number
                                    ORDER BY stint_number))
            SELECT count(*) FROM p WHERE compound = pc
              AND tyre_age_at_start = pa + (openf1_lap_start - ps)""").fetchall()[0][0]
    finally:
        con.close()
    assert stints == [(1, 1, 34, "MEDIUM", 0), (2, 35, last, "HARD", 0)]
    assert stops == [(34, True), (35, False), (36, False), (47, False)]
    assert left == 0


@pytest.mark.slow
def test_continuations_never_make_information_earlier(tmp_path, monkeypatch):
    """Every availability time on the dev DB is at or after the one the same SQL gives with
    the continuation rule switched off (which reproduces the pre-erratum tables): merging a
    pit passage into its set never reveals anything earlier."""
    from f1_strategy.data import canonical, sql

    db = tmp_path / "dev.duckdb"
    shutil.copyfile(DB, db)
    con = duckdb.connect(str(db))
    con.sql("SET TimeZone = 'UTC'")
    derived = "laps_clean pit_stops stints_clean track_status lap_deletions race_eligibility"
    for t in [*derived.split(), "ref_circuit", "ref_tyre_nomination", "ref_event_rules"]:
        con.sql(f"DROP TABLE IF EXISTS {t}")
    rule_on = "coalesce(s.session_name = 'Race' AND"
    load = sql.load

    def rule_off(name):
        text = load(name)
        if name == "stints_clean":
            assert text.count(rule_on) == 1
            text = text.replace(rule_on, "coalesce(false AND")
        return text

    monkeypatch.setattr(sql, "load", rule_off)
    try:
        canonical.create(
            con,
            [r for r in canonical.load_references() if r["season"] in DEV],
            canonical.CleanConfig.from_config(),
        )
    finally:
        con.close()
    con = duckdb.connect()
    con.sql(f"ATTACH '{DB}' AS fix (READ_ONLY)")
    con.sql(f"ATTACH '{db}' AS off (READ_ONLY)")
    checks = {
        "laps_clean": (("session_key", "driver_number", "lap_number"), ("available_at",)),
        "stints_clean": (("session_key", "driver_number", "lap_start"),
                         ("available_at", "end_available_at")),
        "pit_stops": (("session_key", "driver_number", "in_lap"), ("available_at",)),
        "race_eligibility": (("session_key",), ("available_at",)),
    }  # fmt: skip
    try:
        for t, (key, cols) in checks.items():
            k = ", ".join(key)
            on = " AND ".join(f"f.{c} = o.{c}" for c in key)
            for c in cols:
                earlier = con.sql(f"""
                    WITH f AS (SELECT {k}, min({c}) AS v, bool_or({c} IS NULL) AS n
                               FROM fix.{t} GROUP BY ALL),
                         o AS (SELECT {k}, min({c}) AS v, bool_or({c} IS NULL) AS n
                               FROM off.{t} GROUP BY ALL)
                    SELECT count(*) FROM f JOIN o ON {on}
                    WHERE f.v < o.v OR (o.n AND NOT f.n)""").fetchall()[0][0]
                assert earlier == 0, (t, c)
    finally:
        con.close()
