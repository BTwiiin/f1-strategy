"""Scoring side (retrospective): which origins exist, how their stints ended, and the targets.

Nothing here is a forecast input. Targets use the final lap classification (deletions as
finally standing, ``laps_final``); forecast modules may not import this module or query its
tables (static check in tests/test_forecast_scoring.py). Use a separate ``Access`` for
scoring so that forecast code never shares its connection.
"""

from collections.abc import Mapping, Sequence

import numpy as np

from f1_strategy.data import canonical, sql
from f1_strategy.data.access import Access

END_TYPES = ("pit_green", "pit_neutralised", "pit_red_flag", "race_end", "retired")
KEY = ("session_key", "driver_number", "stint_number")


def _columns(rel) -> dict[str, np.ndarray]:
    """Object arrays of a relation, so timestamps stay timezone-aware."""
    rows = rel.fetchall()
    cols = list(zip(*rows, strict=True)) if rows else [()] * len(rel.columns)
    return {c: np.array(v, dtype=object) for c, v in zip(rel.columns, cols, strict=True)}


def prepare(scoring: Access) -> None:
    """Create the retrospective temporary objects on the scoring connection (idempotent)."""
    sql.run(scoring.con, "laps_final")
    canonical.create_result_status(scoring.con)
    sql.run(scoring.con, "result_status_missing")
    missing = scoring.con.sql("SELECT * FROM result_status_missing").fetchall()
    if missing:
        raise ValueError(
            f"{len(missing)} dry-race drivers lack DNF/DNS/DSQ result status, e.g. {missing[:3]}; "
            "end types would misclassify finishers as retirements"
        )
    sql.run(scoring.con, "stint_ends")
    scoring.con.sql(
        "CREATE OR REPLACE TEMP TABLE origin_frame AS " + sql.load("forecast_origin_frame")
    )


def origin_frame(scoring: Access) -> dict[str, np.ndarray]:
    """Every T1 origin with its key and ``t0`` (``forecast_origin_frame.sql``)."""
    return _columns(scoring.con.sql(sql.load("forecast_origin_frame")))


def outcomes(scoring: Access) -> dict[str, np.ndarray]:
    """Per origin: stint length, end type and the finished race's population flags."""
    prepare(scoring)
    return _columns(scoring.con.sql(sql.load("forecast_outcomes")))


def targets(scoring: Access, max_stint_lap: int) -> dict[str, np.ndarray]:
    """Clean target laps of every origin at stint laps <= ``max_stint_lap``."""
    prepare(scoring)
    rel = scoring.con.sql(sql.load("forecast_targets"), params={"max_stint_lap": max_stint_lap})
    return _columns(rel)


def coverage(
    outcome: dict[str, np.ndarray], target: dict[str, np.ndarray], horizons: Sequence[int]
) -> dict[str, np.ndarray]:
    """Per origin (rows of ``outcome``) and horizon h, as defined in M3:
    ``reached_<h>`` (the stint lasted at least h laps), ``target_at_<h>`` (a clean target
    exactly at stint lap h) and ``coverage_<h>`` (at least one clean target at stint
    laps <= h)."""
    laps: dict[tuple, set[int]] = {}
    for *key, j in zip(*(target[k] for k in KEY), target["stint_lap"], strict=True):
        laps.setdefault(tuple(key), set()).add(int(j))
    keys = list(zip(*(outcome[k] for k in KEY), strict=True))
    out: dict[str, np.ndarray] = {}
    for h in horizons:
        out[f"reached_{h}"] = np.array([n >= h for n in outcome["stint_len"]])
        out[f"target_at_{h}"] = np.array([h in laps.get(k, ()) for k in keys])
        out[f"coverage_{h}"] = np.array([min(laps.get(k, {h + 1})) <= h for k in keys])
    return out


def align(
    grid: dict[str, np.ndarray], target: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs (grid row, target row) of the target laps that have a forecast-grid row
    (same origin and stint lap). Scoring only: the forecast side never sees targets."""
    cols = (*KEY, "stint_lap")
    pos = {k: i for i, k in enumerate(zip(*(grid[c] for c in cols), strict=True))}
    pairs = [
        (pos[k], j) for j, k in enumerate(zip(*(target[c] for c in cols), strict=True)) if k in pos
    ]
    if not pairs:
        return np.array([], dtype=int), np.array([], dtype=int)
    g, t = zip(*pairs, strict=True)
    return np.array(g), np.array(t)


def field_mode(stops: Sequence[int]) -> tuple[int | None, tuple[int, ...]]:
    """Most common stop count and the tied counts: ``(mode, ())`` when one count is most
    common, ``(None, counts)`` on a tie, ``(None, ())`` without finishers."""
    counts: dict[int, int] = {}
    for s in stops:
        counts[int(s)] = counts.get(int(s), 0) + 1
    if not counts:
        return None, ()
    top = max(counts.values())
    modes = tuple(sorted(s for s, n in counts.items() if n == top))
    return (modes[0], ()) if len(modes) == 1 else (None, modes)


def field_summary(rows: Sequence[Mapping]) -> dict[int, dict]:
    """Per race: ``dry``, ``checked`` (enters the field check) and, for checked races, the
    field's modal stop count or its tie (rows of ``strategy_field_stops.sql``)."""
    out: dict[int, dict] = {}
    for r in rows:
        race = out.setdefault(int(r["session_key"]), {"dry": bool(r["dry"]),
                              "checked": bool(r["checked"]), "stops": []})  # fmt: skip
        if r["driver_number"] is not None:
            race["stops"].append(int(r["stops"]))
    for race in out.values():
        stops = race.pop("stops")
        race["mode"], race["tie"] = field_mode(stops) if race["checked"] else (None, ())
    return out


def field_stops(scoring: Access, season: int, min_green_share: float) -> dict[int, dict]:
    """``field_summary`` of every race of ``season`` (after-race data, scoring only). Refuses a
    dry race with incomplete result status, as ``prepare`` does."""
    prepare(scoring)
    rel = scoring.con.sql(
        sql.load("strategy_field_stops"),
        params={"season": season, "min_green_share": min_green_share},
    )
    cols = rel.columns
    return field_summary([dict(zip(cols, r, strict=True)) for r in rel.fetchall()])
