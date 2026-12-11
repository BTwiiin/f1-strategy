"""Reproducible report of one development race (M9): B2 stint forecasts against the actual
laps, the strategy comparison row with its field check, and the pit-loss estimate.

    uv run f1-strategy race --session-key <key> [--out <dir>]

Writes ``race_<key>.md`` and ``race_<key>.csv``. Only races of a development season are
accepted; the development database is the only one opened. Every number comes from existing
code: the walk-forward harness with B2 (as in ``season_comparison``), ``strategy.race_row`` and
``season_strategy.field_columns`` (as in ``season_strategy``) and ``season_pit_loss``. No
runtime, timestamp or path enters the files, so a rebuild from the raw cache reproduces them
byte for byte.
"""

import csv
from pathlib import Path

import numpy as np

from f1_strategy import config, runtime, season_pit_loss, season_strategy
from f1_strategy.data.access import Access
from f1_strategy.forecast import harness, origins, scoring, support
from f1_strategy.forecast.b2 import B2
from f1_strategy.forecast.information import AsOf
from f1_strategy.forecast.strategy import StrategyConfig, race_row

KEY = scoring.KEY
HORIZONS = (5, 10, 15)
CSV_COLUMNS = ("driver_number", "stint_number", "compound_code", "lap_start",
               "tyre_age_at_start", "stint_lap", "lap_number", "tyre_age", "observed", "b2",
               "error")  # fmt: skip


class NotADevelopmentRace(SystemExit):
    pass


def _dev() -> Access:
    return Access("dev", runtime.DB_DIR, dev_seasons=runtime.dev_seasons())


def race_info(session_key: int) -> dict:
    """Season, circuit and meeting of a race in the development database; refuses anything
    else (a holdout race is not in that database)."""
    acc = _dev()
    try:
        rows = acc.con.execute(
            "SELECT s.year, s.circuit_short_name, r.meeting_name, r.race_laps, r.event_rules "
            "FROM stg_sessions s JOIN ref_event_rules r USING (meeting_key) "
            "WHERE s.session_key = ? AND s.session_name = 'Race'", [session_key],
        ).fetchall()  # fmt: skip
    finally:
        acc.close()
    if not rows:
        raise NotADevelopmentRace(f"{session_key} is not a race in the development database")
    season, circuit, meeting, laps, rules = rows[0]
    try:
        role = runtime.role(int(season))
    except ValueError:
        role = None
    if role != "dev":
        raise NotADevelopmentRace(f"{session_key} ({season}) is not in a development season")
    return {"session_key": session_key, "season": int(season), "circuit": circuit,
            "meeting": meeting, "laps": int(laps), "event_rules": rules or "default"}  # fmt: skip


def forecasts(season: int, session_key: int) -> tuple[dict, np.ndarray]:
    """Forecast grid of the race's origins and B2's walk-forward forecasts, built as in
    ``season_comparison.forecasts`` (history known at the race start)."""
    cfg = origins.OriginConfig.from_config()
    acc_s = runtime.access(season)
    try:
        frame = scoring.origin_frame(acc_s)
    finally:
        acc_s.close()
    keep = frame["session_key"].astype(int) == session_key
    frame = {c: v[keep] for c, v in frame.items()}
    acc = runtime.access(season)
    try:
        info = AsOf(acc)
        table = origins.origin_table(info, frame, cfg)
        b2 = B2(nominations=support.nominations(info))
        history_at = harness.real_history_at(info, cfg.first_training_race_lap)
        grid, out = harness.run(table, history_at, [b2], cfg.max_stint_lap)
    finally:
        acc.close()
    return grid, out[b2.name]


def scored_laps(season: int, session_key: int, grid: dict, b2: np.ndarray) -> list[dict]:
    """Clean target laps of the race's eligible origins with their B2 forecast (scoring side,
    as the common scored set of ``season_comparison``)."""
    max_lap = config.load("evaluation")["forecast"]["max_stint_lap"]
    acc = runtime.access(season)
    try:
        target = scoring.targets(acc, max_lap)
    finally:
        acc.close()
    mine = target["session_key"].astype(int) == session_key
    target = {c: v[mine] for c, v in target.items()}
    elig = np.flatnonzero(grid["eligible"].astype(bool))
    gi, ti = scoring.align({c: grid[c][elig] for c in (*KEY, "stint_lap")}, target)
    rows = []
    for g, t in zip(elig[gi], ti, strict=True):
        obs, f = float(target["lap_duration"][t]), float(b2[g])
        if not np.isfinite(f):
            raise RuntimeError(f"no B2 forecast for an eligible target lap: {g}")
        rows.append({
            "driver_number": int(grid["driver_number"][g]),
            "stint_number": int(grid["stint_number"][g]),
            "compound_code": str(grid["compound_code"][g]),
            "lap_start": int(grid["lap_start"][g]),
            "tyre_age_at_start": int(grid["tyre_age_at_start"][g]),
            "stint_lap": int(grid["stint_lap"][g]), "lap_number": int(grid["lap_number"][g]),
            "tyre_age": int(grid["tyre_age"][g]), "observed": obs, "b2": f, "error": f - obs,
        })  # fmt: skip
    rows.sort(key=lambda r: (r["driver_number"], r["stint_number"], r["stint_lap"]))
    return rows


def strategy(season: int, session_key: int) -> dict:
    """``race_row`` (records known before the race start) plus the field check."""
    acc_s = runtime.access(season)
    try:
        field = scoring.field_stops(acc_s, season, season_strategy.MIN_GREEN_SHARE)[session_key]
    finally:
        acc_s.close()
    acc = runtime.access(season)
    try:
        row = race_row(AsOf(acc), session_key, StrategyConfig.from_config())
    finally:
        acc.close()
    return row | season_strategy.field_columns(row, field)


def pit_loss(season: int, session_key: int) -> dict:
    """The race's row of the season's pit-loss table, or why it is not scored."""
    p = season_pit_loss.run(season)
    for r in p["races"]:
        if r["session_key"] == session_key:
            return r
    reason = next(x["reason"] for x in p["not_scored"] if x["session_key"] == session_key)
    return {"session_key": session_key, "not_scored": reason}


def run(session_key: int) -> dict:
    race = race_info(session_key)
    grid, b2 = forecasts(race["season"], session_key)
    return {
        "race": race,
        "origins": len(set(grid["origin_row"][grid["eligible"].astype(bool)])),
        "laps": scored_laps(race["season"], session_key, grid, b2),
        "strategy": strategy(race["season"], session_key),
        "pit_loss": pit_loss(race["season"], session_key),
    }


def _f(v: float, d: int = 3, sign: bool = False) -> str:
    if v != v:
        return ""
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def _mae(laps: list[dict], h: int) -> tuple[float, int]:
    e = [abs(r["error"]) for r in laps if r["stint_lap"] <= h]
    return (float(np.mean(e)) if e else float("nan")), len(e)


def write(rep: dict, out_dir: Path) -> None:
    race, laps, s, p = rep["race"], rep["laps"], rep["strategy"], rep["pit_loss"]
    name = f"race_{race['session_key']}"
    with (out_dir / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, CSV_COLUMNS)
        w.writeheader()
        for r in laps:
            w.writerow({c: (f"{r[c]:.4f}" if isinstance(r[c], float) else r[c])
                        for c in CSV_COLUMNS})  # fmt: skip
    by_origin: dict[tuple, list[dict]] = {}
    for r in laps:
        by_origin.setdefault((r["driver_number"], r["stint_number"]), []).append(r)
    L = [
        f"# Race report: {race['meeting']} {race['season']} (session {race['session_key']})",
        "",
        f"Generated by `uv run f1-strategy race --session-key {race['session_key']}`; lap-level "
        f"numbers in [`{name}.csv`]({name}.csv). Circuit {race['circuit']}, {race['laps']} "
        f"scheduled laps, nominated {s['compounds']}, event rules `{race['event_rules']}`.",
        "",
        "## B2 stint forecasts against the actual laps",
        "",
        "Walk-forward B2 forecasts from records known before the race start, at every eligible "
        "origin (a driver leaving the pits on a new set); scored on the clean target laps of "
        "the stint (stint laps 1–15). Seconds; error = forecast − actual.",
        "",
        f"{rep['origins']} eligible origins, {len(by_origin)} with clean target laps, "
        f"{len(laps)} target laps.",
        "",
        "| Driver | Stint | Compound | Start lap | Tyre age at start | Target laps | "
        "B2 MAE, stint laps ≤ 10 | Mean error, stint laps ≤ 15 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for (d, k), rs in by_origin.items():
        mae, n = _mae(rs, 10)
        mean = float(np.mean([r["error"] for r in rs]))
        L.append(f"| {d} | {k} | {rs[0]['compound_code']} | {rs[0]['lap_start']} | "
                 f"{rs[0]['tyre_age_at_start']} | {len(rs)} | "
                 f"{_f(mae) if n else '—'} | {_f(mean, sign=True)} |")  # fmt: skip
    L += ["", "Pooled over the race:", "", "| Horizon | Target laps | B2 MAE |", "|---|---|---|"]
    for h in HORIZONS:
        mae, n = _mae(laps, h)
        L.append(f"| stint laps ≤ {h} | {n} | {_f(mae, 4)} |")
    L += [
        "",
        "## Strategy comparison",
        "",
        'Rule: [`docs/protocol_change.md`](../docs/protocol_change.md), "Strategy comparison on '
        '2024". Δ = best two-stop minus best one-stop plan time; Δ > 0 favours one stop. '
        "Model-implied, not causal; no plan is claimed optimal.",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Best one-stop plan | `{s['best_one_stop']}` |",
        f"| Best two-stop plan | `{s['best_two_stop']}` |",
        f"| Δ (s) | {_f(s['delta'], sign=True)} |",
        f"| 90 % interval (s) | {_f(s['delta_lower'], sign=True)} to "
        f"{_f(s['delta_upper'], sign=True)} |",
        f"| Break-even pit loss (s) | {_f(s['break_even'])} |",
        f"| Pit loss used (s) | {_f(s['pit_loss'])} ({s['pit_loss_level']}) |",
        f"| Call | {s['call']} |",
        f"| Plans excluded by the support limit | {s['excluded_plans']} |",
        f"| Bootstrap samples dropped | {s['dropped_samples']} |",
        "",
        "**Field check** (descriptive and confounded; after-race data): most common stop count "
        f"of the field: {s['field_mode']}; agreement with the call: {s['agreement'] or '—'}.",
        "",
        "## Pit-loss estimate",
        "",
        "Defined as in `reports/m5_baselines.md` S10: the estimate uses usable stops of earlier "
        "dry races only; the race's own stops (final classification) are used only to score it. "
        "Seconds.",
        "",
    ]
    if "not_scored" in p:
        L.append(f"Not scored: {p['not_scored']}.")
    else:
        L += [
            "| Path | Earlier stops | Estimate | Own stops | Own median | Error | Naive | "
            "Naive error |",
            "|---|---|---|---|---|---|---|---|",
            f"| {p['path']} | {p['earlier_stops_used']} | {p['estimate']:.2f} | "
            f"{p['own_stops']} | {p['own_median']:.2f} | {p['error']:+.2f} | "
            f"{p['naive']:.2f} | {p['naive_error']:+.2f} |",
        ]
    L.append("")
    (out_dir / f"{name}.md").write_text("\n".join(L))
