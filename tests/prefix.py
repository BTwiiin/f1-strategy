"""Prefix-invariance helper: rebuild a database from the raw records known at a cutoff.

``truncated_build`` simulates the cache as it would have looked at time ``t``: records not
yet observed are dropped, a lap still running has no duration yet, a stint is listed once its
first lap number is reached and ends at the last started lap, and results are absent until
the session has ended (rules in ``tests/sql/truncate_*.sql``). The derived tables are then
rebuilt with the production code. Prefix invariance holds when ``as_of(t)`` returns the same
rows from the full and the truncated build.
"""

from datetime import datetime
from pathlib import Path

import duckdb

from f1_strategy.data import build as build_mod
from f1_strategy.data import canonical, sql
from f1_strategy.data.access import Access

M3_TABLES = (*canonical.TABLES, *canonical.RETROSPECTIVE)
SQL_DIR = Path(__file__).parent / "sql"
# Raw tables with their own truncation rule; tables with a ``date`` column keep rows dated
# before t; results wait for the session end; the schedule is copied whole.
RULE_FILES = {
    "raw_laps": "truncate_laps",
    "raw_stints": "truncate_stints",
    "raw_pit": "truncate_pit",
}
SCHEDULE = ("raw_sessions", "raw_meetings")
RESULTS = ("raw_session_result", "raw_starting_grid")


def _columns(con: duckdb.DuckDBPyConnection, table: str) -> set[str]:
    return {r[0] for r in con.sql(f"DESCRIBE {table}").fetchall()}


def _truncate(con: duckdb.DuckDBPyConnection, name: str) -> None:
    """Create ``name`` from ``src.<name>`` with the rows known at ``getvariable('t')``."""
    if name in RULE_FILES:
        con.sql((SQL_DIR / f"{RULE_FILES[name]}.sql").read_text())
        return
    source = f"src.{name}"
    if name in SCHEDULE:
        where = "true"
    elif name in RESULTS:
        where = (
            "list_contains(getvariable('sessions'), session_key) AND session_key IN "
            "(SELECT session_key FROM src.stg_session_end WHERE ended_at < getvariable('t'))"
        )
    elif "date" in _columns(con, source):
        where = "list_contains(getvariable('sessions'), session_key) AND date < getvariable('t')"
    else:
        where = "list_contains(getvariable('sessions'), session_key)"
    con.sql(f"CREATE TABLE {name} AS SELECT * FROM {source} WHERE {where}")


def truncated_build(
    full_db: Path,
    out_dir: Path,
    t: datetime,
    sessions: list[int],
    *,
    allowed_seasons: list[int],
    references: list[dict] | None = None,
    clean: canonical.CleanConfig | None = None,
) -> Path:
    """Build ``<out_dir>/dev.duckdb`` from ``full_db``'s raw tables as known at ``t``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_db = out_dir / "dev.duckdb"
    out_db.unlink(missing_ok=True)
    con = duckdb.connect(str(out_db))
    try:
        con.sql("SET TimeZone = 'UTC'")
        con.sql(f"ATTACH '{full_db}' AS src (READ_ONLY)")
        con.execute("SET VARIABLE t = ?::TIMESTAMPTZ", [t])
        sql.set_variables(con, sessions=sessions)
        raw = sorted(
            r[0]
            for r in con.sql(
                "SELECT table_name FROM duckdb_tables() "
                "WHERE database_name = 'src' AND table_name LIKE 'raw_%'"
            ).fetchall()
        )
        # Laps first: the stint rule reads the truncated laps.
        for name in sorted(raw, key=lambda n: n != "raw_laps"):
            _truncate(con, name)
        con.sql("DETACH src")
        present = {n.removeprefix("raw_") for n in raw}
        build_mod.create_derived(con, present, allowed_seasons, references, clean)
    finally:
        con.close()
    return out_db


def views(db_dir: Path, t: datetime, sessions: list[int], dev_seasons: list[int]) -> dict:
    """``as_of(t)`` rows of every M3 table for ``sessions``, as sorted reprs."""
    acc = Access("dev", db_dir, dev_seasons=dev_seasons)
    try:
        keys = ", ".join(map(str, sessions))
        return {
            tbl: sorted(map(repr, acc.as_of(tbl, t).filter(f"session_key IN ({keys})").fetchall()))
            for tbl in M3_TABLES
        }
    finally:
        acc.close()
