"""Model comparison of one season under docs/protocol_change.md: B0, B1, B2 and GAM on the
walk-forward origins and the common scored set, as M5. The GBM rows of
reports/model_comparison_2024.* were produced at commit 8d71209; the GBM code was removed after
e2195bb.

Every model must forecast every row of the common scored set; otherwise the run stops. On
2024, B0, B1 and B2 must also reproduce ``reports/m5_baselines/forecasts_2024.csv`` exactly,
and the common set must be M5's (7,355 target laps, 598 origins). Run by ``season_run``.
"""

import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from f1_strategy import config, runtime
from f1_strategy.forecast import harness, metrics, origins, scoring, support
from f1_strategy.forecast.b1 import B1
from f1_strategy.forecast.b2 import B2
from f1_strategy.forecast.baselines import B0
from f1_strategy.forecast.gam import GAM
from f1_strategy.forecast.information import AsOf

HORIZONS = (5, 10, 15)
DECIDING_H = 10
KEY = scoring.KEY
COLUMNS = ("model", "h", "n", "mae", "rmse", "diff_vs_b2_estimate", "diff_vs_b2_lower",
           "diff_vs_b2_upper", "diff_vs_b2_sd")  # fmt: skip
# M5 reference for the reproduction check: forecasts of B0-B2 and the common set's size.
M5_MODELS = ("B0", "B1", "B2")
M5 = {2024: (runtime.REPORTS / "m5_baselines" / "forecasts_2024.csv", 7355, 598)}


def forecasts(season: int) -> tuple[dict, dict, list]:
    """Walk-forward forecasts of every model on the season's origins."""
    cfg = origins.OriginConfig.from_config()
    acc_s = runtime.access(season)
    try:
        frame = scoring.origin_frame(acc_s)
    finally:
        acc_s.close()
    keep = frame["season"].astype(int) == season
    frame = {c: v[keep] for c, v in frame.items()}
    acc = runtime.access(season)
    try:
        info = AsOf(acc)
        table = origins.origin_table(info, frame, cfg)
        noms = support.nominations(info)
        ms = [B0(), B1(nominations=noms), B2(nominations=noms), GAM(nominations=noms)]
        history_at = harness.real_history_at(info, cfg.first_training_race_lap)
        grid, out = harness.run(table, history_at, ms, cfg.max_stint_lap)
    finally:
        acc.close()
    return grid, out, ms


def check_m5(grid: dict, out: dict, path: Path) -> None:
    """B0, B1 and B2 equal the M5 forecasts on every eligible grid row, bit for bit."""
    with path.open() as f:
        m5 = {(*(int(r[c]) for c in KEY), int(r["stint_lap"])): r for r in csv.DictReader(f)}
    sel = np.flatnonzero(grid["eligible"].astype(bool))
    keys = [(*(int(grid[c][k]) for c in KEY), int(grid["stint_lap"][k])) for k in sel]
    if set(keys) != set(m5):
        raise RuntimeError(f"grid rows differ from M5: {len(set(keys) ^ set(m5))} keys")
    for m in M5_MODELS:
        bad = [k for k, i in zip(keys, sel, strict=True) if repr(float(out[m][i])) != m5[k][m]]
        if bad:
            raise RuntimeError(f"{m} differs from M5 on {len(bad)} rows, e.g. {bad[:3]}")


def scored_set(grid: dict, out: dict, names: Sequence[str], season: int) -> dict[str, np.ndarray]:
    """Common scored set as M5 stage b: target laps of eligible origins in dry races with a
    forecast of every model; stops if a model misses a population row."""
    max_lap = config.load("evaluation")["forecast"]["max_stint_lap"]
    acc = runtime.access(season)
    try:
        outcome = scoring.outcomes(acc)
        target = scoring.targets(acc, max_lap)
    finally:
        acc.close()
    dry = {tuple(int(x) for x in k) for k, d, y in zip(
        zip(*(outcome[c] for c in KEY), strict=True), outcome["dry"], outcome["season"],
        strict=True) if d and int(y) == season}  # fmt: skip
    elig = grid["eligible"].astype(bool)
    gk = {(*(int(grid[c][k]) for c in KEY),) for k in np.flatnonzero(elig)}
    pop = dry & gk
    sub = {c: grid[c][elig] for c in (*KEY, "stint_lap")}
    rows = np.flatnonzero(elig)
    gi, ti = scoring.align(sub, target)
    tkeys = [tuple(int(target[c][t]) for c in KEY) for t in ti]
    in_pop = np.array([k in pop for k in tkeys])
    gi, ti = rows[gi[in_pop]], ti[in_pop]
    gaps = {m: int((~np.isfinite(out[m][gi])).sum()) for m in names}
    if any(gaps.values()):
        raise RuntimeError(f"models without a forecast on population rows: {gaps}")
    return {
        "race": target["session_key"][ti].astype(int),
        "origin": np.array([hash(tkeys[t]) for t in np.flatnonzero(in_pop)]),
        "stint_lap": target["stint_lap"][ti].astype(int),
        "observed": target["lap_duration"][ti].astype(float),
        **{m: out[m][gi] for m in names},
    }


def compare(s: dict, names: Sequence[str]) -> list[dict]:
    """MAE and RMSE per model and horizon; paired MAE difference against B2 (race-cluster
    bootstrap, [metrics] settings)."""
    mc = metrics.MetricsConfig.from_config()
    sl, race = s["stint_lap"], s["race"]
    err = {m: s[m] - s["observed"] for m in names}
    rows = []
    for m in names:
        for h in HORIZONS:
            mae, rmse, n = metrics.pooled(err[m], sl, h)
            r = {"model": m, "h": h, "n": n, "mae": mae, "rmse": rmse}
            if m != "B2":
                d = metrics.paired_mae_difference(
                    np.abs(err[m][sl <= h]), np.abs(err["B2"][sl <= h]), race[sl <= h],
                    mc.bootstrap_samples, mc.bootstrap_seed, mc.ci_level,
                )  # fmt: skip
                r |= {f"diff_vs_b2_{k}": v for k, v in d.items()}
            rows.append(r)
    return rows


def winner(rows: list[dict]) -> str:
    """docs/protocol_change.md: among models whose h = 10 interval against B2 lies below 0,
    the lowest h = 10 MAE; otherwise B2."""
    at = [r for r in rows if r["h"] == DECIDING_H]
    beat = [r for r in at if r["model"] != "B2" and r["diff_vs_b2_upper"] < 0]
    return min(beat, key=lambda r: r["mae"])["model"] if beat else "B2"


def run(season: int) -> dict:
    """Forecasts, the common set (checked against M5 where it exists) and the comparison."""
    grid, out, ms = forecasts(season)
    names = [m.name for m in ms]
    if season in M5:
        check_m5(grid, out, M5[season][0])
    s = scored_set(grid, out, names, season)
    n_set = {"laps": int(s["race"].size), "origins": len(set(s["origin"])),
             "races": len(set(s["race"]))}  # fmt: skip
    print(f"common set: {n_set}", flush=True)
    if season in M5 and (n_set["laps"], n_set["origins"]) != M5[season][1:]:
        raise RuntimeError(f"common scored set differs from M5: {n_set}")
    rows = compare(s, names)
    return {"names": names, "set": n_set, "rows": rows, "winner": winner(rows),
            "m5_checked": season in M5}  # fmt: skip


def write(res: dict, season: int, out_dir: Path) -> None:
    with (out_dir / f"model_comparison_{season}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(res["rows"])
    by = {(r["model"], r["h"]): r for r in res["rows"]}
    n = res["set"]
    lines = [
        f"# Model comparison on {season}",
        "",
        "Rule: [`docs/protocol_change.md`](../docs/protocol_change.md). Generated by "
        f"`uv run python -m f1_strategy.season_run --season {season}`; raw numbers in "
        f"[`model_comparison_{season}.csv`](model_comparison_{season}.csv).",
        "",
        f"- **Set:** walk-forward origins and common scored set: {n['laps']:,} target laps, "
        f"{n['origins']} origins, {n['races']} dry races. Every model forecasts every row.",
        "- **Reproduction check against M5:** "
        + (
            "B0, B1 and B2 reproduce the M5 forecasts bit for bit."
            if res["m5_checked"]
            else "none for this season."
        ),  # fmt: skip
        "- **MAE:** in seconds, over target laps at stint laps ≤ h.",
        "- **Paired difference:** MAE(model) − MAE(B2) at h = 10, with a 90 % race-cluster "
        "bootstrap interval. A negative value means the model is more accurate than B2.",
        "",
        "| Model | MAE h=5 | MAE h=10 | MAE h=15 | MAE − B2 at h=10 [90 %] |",
        "|---|---|---|---|---|",
    ]
    for m in res["names"]:
        r = by[(m, DECIDING_H)]
        d = ("—" if m == "B2" else f"{r['diff_vs_b2_estimate']:+.4f} "
             f"[{r['diff_vs_b2_lower']:+.4f}, {r['diff_vs_b2_upper']:+.4f}]")  # fmt: skip
        lines.append(f"| {m} | " + " | ".join(f"{by[(m, h)]['mae']:.4f}" for h in HORIZONS)
                     + f" | {d} |")  # fmt: skip
    lines += ["", f"**Result:** {res['winner']} (the rule's winner; B2 stays if no model beats "
              "it).", ""]  # fmt: skip
    (out_dir / f"model_comparison_{season}.md").write_text("\n".join(lines))
