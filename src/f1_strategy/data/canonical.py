"""Canonical lap-level tables (M3), derived inside the DuckDB build from the ``stg_*`` views.

Rules are defined in docs/evaluation.md (Lap classification); data issues and their handling
in docs/data_quality.md. Every derived row carries ``available_at``: the time by which every
record that could change the row is known. When that time cannot be established from the
data (for example, whether a lap is an in-lap before the next lap has started), the row is
never available rather than given an estimated time. Late corrections (lap deletions and
reinstatements) and interval ends (``track_status.end_at``, ``stints_clean.lap_end``) are
stored with their own timestamps and masked by the access layer.

Each derivation step is a file in ``f1_strategy/data/sql``, run in order by ``create``. This
module holds what SQL does not express well: reference loading and validation, and the
track-status state machine.
"""

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb

from f1_strategy import config
from f1_strategy.data import sql
from f1_strategy.simulation.plans import load_event_rules

REFERENCE_CSV = config.CONFIG_DIR / "reference" / "events.csv"
# Primary exclusion reasons in priority order (docs/evaluation.md). ``deleted`` is applied by
# the access layer at the checkpoint and is therefore last.
REASONS = (
    "no_timing",
    "post_finish",
    "wet_conditions",
    "no_tyre_info",
    "red_flag",
    "first_lap",
    "pit_lap",
    "neutralised",
    "status_unknown",
    "double_yellow",
    "timing_inconsistent",
    "outlier",
    "deleted",
)
TABLES = ("track_status", "stints_clean", "pit_stops", "lap_deletions", "laps_clean")
RETROSPECTIVE = ("race_eligibility",)
REFERENCE = ("ref_circuit", "ref_tyre_nomination", "ref_event_rules")

# Columns read from each staging view; missing views or columns are read as NULL so that the
# derivation also runs on partial caches (e.g. sessions without a pit endpoint).
_SOURCES: dict[str, dict[str, str]] = {
    "laps": {
        "session_key": "BIGINT",
        "meeting_key": "BIGINT",
        "driver_number": "BIGINT",
        "lap_number": "BIGINT",
        "date_start": "TIMESTAMPTZ",
        "lap_duration": "DOUBLE",
        "duration_sector_1": "DOUBLE",
        "duration_sector_2": "DOUBLE",
        "duration_sector_3": "DOUBLE",
        "is_pit_out_lap": "BOOLEAN",
        "available_at": "TIMESTAMPTZ",
    },
    "stints": {
        "session_key": "BIGINT",
        "driver_number": "BIGINT",
        "stint_number": "BIGINT",
        "lap_start": "BIGINT",
        "lap_end": "BIGINT",
        "compound": "VARCHAR",
        "tyre_age_at_start": "BIGINT",
        "available_at": "TIMESTAMPTZ",
    },
    "pit": {
        "session_key": "BIGINT",
        "driver_number": "BIGINT",
        "lap_number": "BIGINT",
        "lane_duration": "DOUBLE",
        "stop_duration": "DOUBLE",
        "available_at": "TIMESTAMPTZ",
    },
    "race_control": {
        "session_key": "BIGINT",
        "date": "TIMESTAMPTZ",
        "lap_number": "BIGINT",
        "flag": "VARCHAR",
        "scope": "VARCHAR",
        "sector": "BIGINT",
        "message": "VARCHAR",
    },
    "weather": {
        "session_key": "BIGINT",
        "date": "TIMESTAMPTZ",
        "air_temperature": "DOUBLE",
        "track_temperature": "DOUBLE",
        "humidity": "DOUBLE",
        "rainfall": "DOUBLE",
        "wind_speed": "DOUBLE",
    },
    "intervals": {
        "session_key": "BIGINT",
        "driver_number": "BIGINT",
        "date": "TIMESTAMPTZ",
        "interval": "VARCHAR",
        "gap_to_leader": "VARCHAR",
    },
    "position": {
        "session_key": "BIGINT",
        "driver_number": "BIGINT",
        "date": "TIMESTAMPTZ",
        "position": "BIGINT",
    },
    "session_result": {
        "session_key": "BIGINT",
        "driver_number": "BIGINT",
        "position": "BIGINT",
        "number_of_laps": "BIGINT",
    },
    "meetings": {
        "meeting_key": "BIGINT",
        "circuit_key": "BIGINT",
        "circuit_short_name": "VARCHAR",
        "location": "VARCHAR",
        "country_name": "VARCHAR",
    },
}


@dataclass(frozen=True)
class CleanConfig:
    timing_tolerance_s: float
    sector_tolerance_s: float
    outlier_ratio: float
    outlier_window_s: int
    outlier_min_reference_laps: int
    min_green_flag_lap_share: float
    gate_min_green_flag_lap_share: float

    @classmethod
    def from_config(cls, evaluation: dict[str, Any] | None = None, **overrides: Any) -> CleanConfig:
        ev = config.load("evaluation") if evaluation is None else evaluation
        values = {
            **ev["clean_laps"],
            "min_green_flag_lap_share": ev["eligibility"]["min_green_flag_lap_share"],
            "gate_min_green_flag_lap_share": ev["feasibility_gate"][
                "eligibility_min_green_flag_lap_share"
            ],
        }
        return cls(**(values | overrides))


def load_references(
    path: Path = REFERENCE_CSV, config_dir: Path = config.CONFIG_DIR
) -> list[dict[str, Any]]:
    """Event reference rows (nomination, scheduled distance, merged tyre rules), validated."""
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out, seen = [], set()
    for r in rows:
        key = (int(r["season"]), int(r["meeting_key"]))
        if key in seen:
            raise ValueError(f"duplicate reference row {key}")
        seen.add(key)
        codes = (r["hard"], r["medium"], r["soft"])
        rules = load_event_rules(
            int(r["race_laps"]), codes, r["event_rules"] or None, config_dir
        )  # validates the C-codes, distance and rule keys
        if [int(c[1:]) for c in codes] != sorted(int(c[1:]) for c in codes):
            raise ValueError(f"{key}: hard/medium/soft must be ordered hardest first: {codes}")
        if not r["source"].startswith("https://"):
            raise ValueError(f"{key}: a source URL is required")
        out.append(
            {
                "season": key[0],
                "meeting_key": key[1],
                "meeting_name": r["meeting_name"],
                "race_laps": rules.race_laps,
                "hard": codes[0],
                "medium": codes[1],
                "soft": codes[2],
                "min_distinct_dry_compounds": rules.min_distinct_dry_compounds,
                "min_pit_stops": rules.min_pit_stops,
                "max_stint_laps": rules.max_stint_laps,
                "max_set_age_laps": rules.max_set_age_laps,
                "event_rules": r["event_rules"] or None,
                "source": r["source"],
            }
        )
    return out


# --- track status --------------------------------------------------------------------------


def status_event(message: str | None, flag: str | None, scope: str | None) -> str | None:
    """Map one race-control message to a track-status event (docs/evaluation.md)."""
    m = (message or "").upper()
    if m == "SESSION STARTED":
        return "START"
    if m == "SESSION FINISHED" or flag == "CHEQUERED":
        return "FINISH"
    if flag == "RED" or m == "SESSION ABORTED":
        return "RED"
    if m == "VIRTUAL SAFETY CAR DEPLOYED":
        return "VSC"
    if m == "VIRTUAL SAFETY CAR ENDING":
        return "VSC_END"
    if m == "SAFETY CAR DEPLOYED":
        return "SC"
    if m == "SAFETY CAR IN THIS LAP" or m.startswith("SAFETY CAR WILL ENTER"):
        return "SC_END"
    if flag == "CLEAR" and scope == "Track":
        return "CLEAR"
    if "RESUME" in m and "ROLLING START" in m:
        return "ROLLING"
    return None


def status_intervals(events: list[tuple[datetime, str]]) -> tuple[list, list[datetime]]:
    """Causal state machine over one session's ordered events.

    Returns ``(intervals, restarts)``: ``intervals`` are ``(state, start, end)`` with
    ``start=None`` for the initial interval and ``end=None`` for the open last one;
    ``restarts`` are the times of ``SESSION STARTED`` that end a red flag.
    """
    state, started, rolling = "UNKNOWN", False, False
    changes: list[tuple[datetime | None, str]] = [(None, state)]
    restarts = []
    for at, ev in events:
        new = state
        if ev == "ROLLING":
            rolling = True
        elif ev == "START":
            if state == "RED":
                restarts.append(at)
            new, started, rolling = ("SC" if rolling else "GREEN"), True, False
        elif ev == "FINISH":
            new = "FINISHED"
        elif ev == "RED":
            new, rolling = "RED", False
        elif state in ("RED", "FINISHED") or not started:
            pass  # only SESSION STARTED ends these (and the initial unknown state)
        elif ev == "SC":
            new = "SC"  # also from VSC: a VSC can be upgraded to a safety car
        elif ev == "VSC":
            new = "VSC" if state in ("GREEN", "VSC", "UNKNOWN") else "UNKNOWN"
        elif ev == "SC_END":
            new = "SC" if state == "SC" else "UNKNOWN"
        elif ev == "VSC_END":
            new = "VSC" if state == "VSC" else "UNKNOWN"
        elif ev == "CLEAR":
            new = "GREEN"
        if new != state:
            changes.append((at, new))
            state = new
    intervals = [
        (s, start, changes[i + 1][0] if i + 1 < len(changes) else None)
        for i, (start, s) in enumerate(changes)
    ]
    return intervals, restarts


def yellow_intervals(rows: list[tuple]) -> list[tuple]:
    """Per-sector yellow periods ``(kind, sector, start, end)`` from ordered messages."""
    open_: dict[int, tuple[str, datetime]] = {}
    out = []

    def close(sector: int, at: datetime) -> None:
        kind, start = open_.pop(sector)
        out.append((kind, sector, start, at))

    for at, message, flag, scope, sector in rows:
        ev = status_event(message, flag, scope)
        if flag in ("YELLOW", "DOUBLE YELLOW") and scope == "Sector" and sector is not None:
            kind = "DOUBLE_YELLOW" if flag == "DOUBLE YELLOW" else "YELLOW"
            if sector in open_ and open_[sector][0] != kind:
                close(sector, at)
            if sector not in open_:
                open_[sector] = (kind, at)
        elif flag == "CLEAR" and scope == "Sector" and sector in open_:
            close(sector, at)
        elif ev in ("CLEAR", "RED", "START"):
            for s in sorted(open_):
                close(s, at)
    out += [(kind, s, start, None) for s, (kind, start) in sorted(open_.items())]
    return out


def _create_track_status(con: duckdb.DuckDBPyConnection) -> None:
    sessions = [r[0] for r in con.sql("SELECT session_key FROM stg_sessions ORDER BY 1").fetchall()]
    rows = con.sql(
        "SELECT session_key, date, message, flag, scope, sector FROM src_race_control "
        "WHERE date IS NOT NULL ORDER BY session_key, date, message"
    ).fetchall()
    by_session: dict[int, list] = {}
    for r in rows:
        by_session.setdefault(r[0], []).append(r[1:])
    status, events, restarts = [], [], []
    for key in sessions:
        msgs = by_session.get(key, [])
        evs = [(m[0], e) for m in msgs if (e := status_event(m[1], m[2], m[3])) is not None]
        events += [(key, at, e) for at, e in evs]
        intervals, rs = status_intervals(evs)
        status += [(key, s, None, start, end) for s, start, end in intervals]
        restarts += [(key, at) for at in rs]
        status += [(key, k, sec, start, end) for k, sec, start, end in yellow_intervals(msgs)]
    con.sql(
        "CREATE TEMP TABLE status_events (session_key BIGINT, event_at TIMESTAMPTZ, event VARCHAR)"
    )
    con.sql("CREATE TEMP TABLE restarts (session_key BIGINT, event_at TIMESTAMPTZ)")
    con.sql(
        "CREATE TEMP TABLE ts_raw (session_key BIGINT, kind VARCHAR, sector BIGINT, "
        "start_at TIMESTAMPTZ, end_at TIMESTAMPTZ)"
    )
    if events:
        con.executemany("INSERT INTO status_events VALUES (?, ?, ?)", events)
    if restarts:
        con.executemany("INSERT INTO restarts VALUES (?, ?)", restarts)
    if status:
        con.executemany("INSERT INTO ts_raw VALUES (?, ?, ?, ?, ?)", status)
    sql.run(con, "track_status")


# --- orchestration -------------------------------------------------------------------------


def _create_sources(con: duckdb.DuckDBPyConnection) -> None:
    views = {r[0] for r in con.sql("SELECT view_name FROM duckdb_views()").fetchall()}
    for name, cols in _SOURCES.items():
        if f"stg_{name}" in views:
            have = {r[0] for r in con.sql(f"DESCRIBE stg_{name}").fetchall()}
            sel = ", ".join(
                f"CAST({c} AS {t}) AS {c}" if c in have else f"NULL::{t} AS {c}"
                for c, t in cols.items()
            )
            sql = f"SELECT {sel} FROM stg_{name}"
        else:
            sel = ", ".join(f"NULL::{t} AS {c}" for c, t in cols.items())
            sql = f"SELECT {sel} WHERE false"
        con.sql(f"CREATE TEMP VIEW src_{name} AS {sql}")


RESULT_STATUS = {"dnf": "BOOLEAN", "dns": "BOOLEAN", "dsq": "BOOLEAN"}


def create_result_status(con: duckdb.DuckDBPyConnection) -> None:
    """Temporary view ``result_status`` (session_key, driver_number, dnf, dns, dsq) over the
    staged results, read at query time; flags missing from a partial cache read as NULL."""
    have = {r[0] for r in con.sql("DESCRIBE stg_session_result").fetchall()}
    flags = ", ".join(
        f"CAST({c} AS {t}) AS {c}" if c in have else f"NULL::{t} AS {c}"
        for c, t in RESULT_STATUS.items()
    )
    con.sql(
        "CREATE OR REPLACE TEMP VIEW result_status AS "
        f"SELECT session_key, driver_number, {flags} FROM stg_session_result"
    )


def _create_references(con: duckdb.DuckDBPyConnection, references: list[dict[str, Any]]) -> None:
    sql.run(con, "references")
    rules_cols = (
        "season meeting_key meeting_name race_laps min_distinct_dry_compounds min_pit_stops "
        "max_stint_laps max_set_age_laps event_rules source"
    ).split()
    for r in references:
        con.execute(
            f"INSERT INTO ref_event_rules VALUES ({', '.join('?' * len(rules_cols))})",
            [r[c] for c in rules_cols],
        )
        for label, code in (("HARD", r["hard"]), ("MEDIUM", r["medium"]), ("SOFT", r["soft"])):
            con.execute(
                "INSERT INTO ref_tyre_nomination VALUES (?, ?, ?, ?, ?)",
                [r["season"], r["meeting_key"], label, code, r["source"]],
            )


def create(
    con: duckdb.DuckDBPyConnection, references: list[dict[str, Any]], cfg: CleanConfig
) -> None:
    """Create the reference and canonical tables from the staging views, in dependency order.

    Each step is a file in ``f1_strategy/data/sql``; its header explains the rules.
    """
    sql.set_variables(
        con,
        timing_tolerance_s=cfg.timing_tolerance_s,
        sector_tolerance_s=cfg.sector_tolerance_s,
        outlier_ratio=cfg.outlier_ratio,
        outlier_window_s=cfg.outlier_window_s,
        outlier_min_reference_laps=cfg.outlier_min_reference_laps,
        min_green_flag_lap_share=cfg.min_green_flag_lap_share,
        gate_min_green_flag_lap_share=cfg.gate_min_green_flag_lap_share,
    )
    _create_sources(con)
    _create_references(con, references)
    _create_track_status(con)  # state machine in Python, then track_status.sql
    for step in (
        "lap_base",
        "stints_clean",
        "lap_deletions",
        "lap_features",
        "laps_clean",
        "pit_stops",
        "race_eligibility",
    ):
        sql.run(con, step)
