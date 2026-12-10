"""Error of the D14 pit-loss estimate on one season, defined as in reports/m5_baselines.md S10.

Estimate for a race: the median loss of usable stops at the same circuit in earlier dry races,
otherwise the median of all earlier usable stops (global). Naive: the global median for every
race. Error = estimate − median of the race's own usable stops (final lap classification), for
dry races with at least ``pit_loss.min_stops_for_error`` usable own stops. Descriptive only.
Scoring side (it reads the races' own stops). Run by ``season_run``.
"""

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path

import duckdb
import numpy as np

from f1_strategy import config, runtime
from f1_strategy.data import sql as sqlfiles
from f1_strategy.data.access import Access
from f1_strategy.forecast import scoring
from f1_strategy.forecast.information import AsOf
from f1_strategy.forecast.pit_loss import PitLossConfig, PitLossReader, stop_losses

COLUMNS = ("session_key", "circuit_key", "path", "earlier_stops_used", "estimate", "own_stops",
           "own_median", "error", "naive", "naive_error", "few_circuit_stops")  # fmt: skip
GROUPS = ("circuit", "circuit_fewer_than_min_earlier_stops", "circuit_at_least_min_earlier_stops",
          "global", "all")  # fmt: skip
QUANTILES = (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1)


def own_pit_tables(acc: Access, season: int):
    """Scoring side: candidate stops of the season's dry races and their laps under the final
    classification."""
    scoring.prepare(acc)
    out = []
    for name in ("pit_loss_own_stops", "pit_loss_own_laps"):
        rel = acc.con.sql(sqlfiles.load(name), params={"season": season})
        rows = rel.fetchall()
        cols = list(zip(*rows, strict=True)) if rows else [()] * len(rel.columns)
        out.append({c: np.array(v, dtype=object) for c, v in zip(rel.columns, cols, strict=True)})
    return out


def error_rows(
    races: Sequence[int],
    estimates: Mapping[int, Mapping],
    circuits: Mapping[int, int | None],
    dry: Mapping[int, bool],
    stop_race: np.ndarray,
    loss: np.ndarray,
    min_stops: int,
) -> tuple[list[dict], list[dict]]:
    """Scored rows (S10's table) and the races not scored, with the reason. ``stop_race`` and
    ``loss`` hold one entry per candidate stop; a NaN loss is not usable."""
    rows, not_scored = [], []
    for sk in races:
        own = loss[(stop_race.astype(int) == sk) & np.isfinite(loss)]
        e = estimates[sk]
        if not dry.get(sk):
            not_scored.append({"session_key": sk, "reason": "not a dry race"})
            continue
        if own.size < min_stops:
            not_scored.append({"session_key": sk, "reason": f"{own.size} usable own stops"})
            continue
        own_median = float(np.median(own))
        rows.append({
            "session_key": sk, "circuit_key": circuits[sk], "path": e["level"],
            "earlier_stops_used": e["stops_used"], "estimate": e["value"],
            "own_stops": int(own.size), "own_median": own_median,
            "error": e["value"] - own_median, "naive": e["naive"],
            "naive_error": e["naive"] - own_median,
            "few_circuit_stops": e["level"] == "circuit" and e["stops_used"] < min_stops,
        })  # fmt: skip
    return rows, not_scored


def _error_summary(err: list[float]) -> dict:
    e = np.array(err, dtype=float)
    if not e.size:
        return {"races": 0}
    return {"races": int(e.size), "mean": float(e.mean()), "median": float(np.median(e)),
            "mae": float(np.abs(e).mean())}  # fmt: skip


def summary(rows: Sequence[Mapping]) -> dict:
    """D14 and naive error by path: same-circuit (split by the earlier-stop count), global,
    all scored."""
    sel = {
        "circuit": [r for r in rows if r["path"] == "circuit"],
        "circuit_fewer_than_min_earlier_stops": [r for r in rows if r["few_circuit_stops"]],
        "circuit_at_least_min_earlier_stops":
            [r for r in rows if r["path"] == "circuit" and not r["few_circuit_stops"]],
        "global": [r for r in rows if r["path"] == "global"],
        "all": list(rows),
    }  # fmt: skip
    return {
        k: {"d14": _error_summary([r["error"] for r in v]),
            "naive": _error_summary([r["naive_error"] for r in v])}
        for k, v in sel.items()
    }  # fmt: skip


def run(season: int) -> dict:
    pcfg = PitLossConfig.from_config()
    min_stops = config.load("model")["pit_loss"]["min_stops_for_error"]
    acc = runtime.access(season)
    try:
        info = AsOf(acc)
        reader = PitLossReader(info, pcfg)
        races = [
            int(sk)
            for sk, _ in info.reference("sessions")
            .filter("session_name = 'Race'")
            .filter(duckdb.ColumnExpression("year") == duckdb.ConstantExpression(season))
            .project("session_key, date_start")
            .order("date_start")
            .fetchall()
        ]
        est = {sk: reader.estimate_for(sk) for sk in races}
        circuit = {sk: reader.circuit.get(sk) for sk in races}
    finally:
        acc.close()
    acc = runtime.access(season)
    try:
        stops, laps = own_pit_tables(acc, season)
        dry = dict(acc.con.sql("SELECT session_key, dry FROM race_eligibility").fetchall())
        loss = stop_losses(stops, laps, pcfg)
    finally:
        acc.close()
    rows, not_scored = error_rows(races, est, circuit, dry, stops["session_key"], loss, min_stops)
    usable = loss[np.isfinite(loss)]
    return {
        "min_stops_for_error": min_stops,
        "races": rows,
        "not_scored": not_scored,
        "summary": summary(rows),
        "per_stop_loss": {
            "candidate_stops": int(loss.size),
            "usable_stops": int(usable.size),
            "quantiles": [float(np.quantile(usable, p)) for p in QUANTILES] if usable.size else [],
            "mean": float(usable.mean()) if usable.size else float("nan"),
            "sd": float(usable.std(ddof=1)) if usable.size > 1 else float("nan"),
        },
    }


def write(p: dict, season: int, out_dir: Path) -> None:
    name = f"pit_loss_{season}"
    with (out_dir / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(p["races"])
    k = p["min_stops_for_error"]
    L = [
        f"# Green-flag pit loss on {season} (D14)",
        "",
        "Defined as in `reports/m5_baselines.md` S10. Descriptive only; no verdict. Estimate "
        "for a race: the median loss of usable stops at the same circuit in earlier dry races, "
        "otherwise the median of all earlier usable stops (*global*). Naive: the global median "
        "for every race. Error = estimate − median of the race's own usable stops (final lap "
        f"classification), for dry races with at least {k} usable own stops. Seconds. Generated "
        f"by `uv run python -m f1_strategy.season_run --season {season}`; raw numbers in "
        f"[`{name}.csv`]({name}.csv).",
        "",
        "| Race | Path | Earlier stops | Estimate | Own stops | Own median | Error | Naive | "
        "Naive error |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in p["races"]:
        mark = " †" if r["few_circuit_stops"] else ""
        L.append(f"| {r['session_key']} | {r['path']}{mark} | {r['earlier_stops_used']} | "
                 f"{r['estimate']:.2f} | {r['own_stops']} | {r['own_median']:.2f} | "
                 f"{r['error']:+.2f} | {r['naive']:.2f} | {r['naive_error']:+.2f} |")  # fmt: skip
    L += ["", f"† Same-circuit estimate resting on fewer than {k} earlier stops (marked only).",
          "", "Not scored: " + ("; ".join(f"{x['session_key']} ({x['reason']})"
                                          for x in p["not_scored"]) or "none") + ".", "",
          "## Error summary", "",
          "| Races | n | D14 mean | D14 median | D14 MAE | Naive mean | Naive median | "
          "Naive MAE |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    labels = {
        "circuit": "same-circuit",
        "circuit_fewer_than_min_earlier_stops": f"… resting on < {k} earlier stops",
        "circuit_at_least_min_earlier_stops": f"… resting on ≥ {k} earlier stops",
        "global": "global",
        "all": "all scored",
    }
    for key, label in labels.items():
        d, n = p["summary"][key]["d14"], p["summary"][key]["naive"]
        if d["races"]:
            L.append(f"| {label} | {d['races']} | {d['mean']:+.2f} | {d['median']:+.2f} | "
                     f"{d['mae']:.2f} | {n['mean']:+.2f} | {n['median']:+.2f} | "
                     f"{n['mae']:.2f} |")  # fmt: skip
        else:
            L.append(f"| {label} | 0 | — | — | — | — | — | — |")
    s = p["per_stop_loss"]
    L += ["", f"## Per-stop loss (usable stops of {season} dry races, final classification)", "",
          f"{s['usable_stops']} usable of {s['candidate_stops']} candidate stops; mean "
          f"{s['mean']:.2f}, SD {s['sd']:.2f}.", "",
          "| min | 10 % | 25 % | median | 75 % | 90 % | max |", "|---|---|---|---|---|---|---|",
          "| " + " | ".join(f"{v:.2f}" for v in s["quantiles"]) + " |", ""]  # fmt: skip
    (out_dir / f"{name}.md").write_text("\n".join(L))
