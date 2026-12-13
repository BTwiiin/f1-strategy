"""In-stint forecast, scoring side (docs/protocol_change.md, "In-stint forecast").

- ``origin_rows``: per M5-population origin of a season (eligible origin, dry race, B2 forecast
  from the stint start), the checkpoint ``t_k``, the clean in-stint laps known then, the naive
  level, the mean B2 residual, and the clean targets after ``s_k`` (final classification).
- ``weight``: ``w_k``, fixed once from ``weight_season`` (2023): the OLS slope (with intercept,
  intercept dropped) of the mean B2 residual over the targets on the mean B2 residual of the
  in-stint laps, one point per origin.
- ``run`` and ``write``: the declared comparison on a season and its report. On 2024, B2 on the
  set must equal M5's forecasts bit for bit, or the run stops.

    uv run python -m f1_strategy.season_instint --weights
    uv run f1-strategy instint --season 2024 [--out DIR]
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from f1_strategy import config, runtime
from f1_strategy.data import sql as sqlfiles
from f1_strategy.data.access import Access
from f1_strategy.forecast import harness, instint, metrics, origins, scoring, support
from f1_strategy.forecast.b2 import B2
from f1_strategy.forecast.information import AsOf

KEY = scoring.KEY
M5_FILE = runtime.REPORTS / "m5_baselines" / "forecasts_2024.csv"
MODELS = ("B2", "naive", "shift", "shift_w1")
SUBSETS = {"all": 15, "le10": 10}  # targets at stint laps <= this
CSV_COLUMNS = ("k", "weight", "subset", "model", "stint_lap", "n", "mae", "mean_error",
               "diff_vs_b2_estimate", "diff_vs_b2_lower", "diff_vs_b2_upper",
               "diff_vs_naive_estimate", "diff_vs_naive_lower", "diff_vs_naive_upper")  # fmt: skip


def _access(season: int) -> Access:
    """A burn-in season is not scored by ``runtime.access``; it is read from the development
    database like every other development-database season."""
    if season in config.load("evaluation")["splits"]["burn_in_seasons"]:
        return Access("dev", runtime.DB_DIR, dev_seasons=runtime.dev_seasons())
    return runtime.access(season)


def origin_rows(season: int, k: int) -> list[dict]:
    cfg, icfg = origins.OriginConfig.from_config(), instint.InStintConfig.from_config()
    max_lap = cfg.max_stint_lap
    acc_s = _access(season)
    try:
        frame = scoring.origin_frame(acc_s)
        outcome = scoring.outcomes(acc_s)
        target = scoring.targets(acc_s, max_lap)
        times: dict[tuple, list] = {}
        for sk, d, st, t in acc_s.con.sql(sqlfiles.load("instint_lap_times")).fetchall():
            times.setdefault((sk, d, st), []).append(t)
    finally:
        acc_s.close()
    keep = frame["season"].astype(int) == season
    frame = {c: v[keep] for c, v in frame.items()}
    keys = zip(*(outcome[c] for c in KEY), strict=True)
    dry = {tuple(int(x) for x in key) for key, ok in zip(keys, outcome["dry"], strict=True) if ok}
    tgt: dict[tuple, list[tuple[int, float]]] = {}
    for *key, j, y in zip(*(target[c] for c in KEY), target["stint_lap"], target["lap_duration"],
                          strict=True):  # fmt: skip
        tgt.setdefault(tuple(int(x) for x in key), []).append((int(j), float(y)))
    acc = _access(season)
    rows = []
    try:
        info = AsOf(acc)
        table = origins.origin_table(info, frame, cfg)
        b2 = B2(nominations=support.nominations(info))
        history_at = harness.real_history_at(info, cfg.first_training_race_lap)
        grid, out = harness.run(table, history_at, [b2], max_lap)
        f = out[b2.name]
        for i in np.flatnonzero(table["eligible"].astype(bool)):
            key = tuple(int(table[c][i]) for c in KEY)
            sel = np.flatnonzero(grid["origin_row"] == i)
            fc = {int(grid["stint_lap"][g]): float(f[g]) for g in sel}
            if key not in dry or not all(np.isfinite(list(fc.values()))):
                continue
            cp = instint.checkpoint(info, *key, times.get(key, []), k,
                                    icfg.max_checkpoint_stint_lap)  # fmt: skip
            if cp is None:
                continue
            t_k, laps = cp
            s_k = laps[-1][0]
            later = [(j, y) for j, y in tgt.get(key, []) if j > s_k]
            if not later:
                continue
            rows.append({
                "session_key": key[0], "driver_number": key[1], "stint_number": key[2],
                "t_k": t_k, "s_k": s_k, "in_stint_laps": len(laps),
                "naive": instint.naive(laps, icfg.naive_laps),
                "residual": instint.mean_residual(laps, fc),
                "targets": [(j, y, fc[j]) for j, y in later],
            })  # fmt: skip
    finally:
        acc.close()
    return rows


def weight(k: int) -> tuple[float, int]:
    """``(w_k, n)`` from ``weight_season`` only (module docstring)."""
    rows = origin_rows(instint.InStintConfig.from_config().weight_season, k)
    x = np.array([r["residual"] for r in rows])
    y = np.array([np.mean([obs - f for _, obs, f in r["targets"]]) for r in rows])
    xc = x - x.mean()
    return float(xc @ (y - y.mean()) / (xc @ xc)), len(rows)


def check_m5(rows: list[dict]) -> int:
    """B2 on every target row equals M5's ``forecasts_2024.csv`` bit for bit; returns the rows
    checked."""
    with M5_FILE.open() as f:
        m5 = {(*(int(r[c]) for c in KEY), int(r["stint_lap"])): r["B2"]
              for r in csv.DictReader(f)}  # fmt: skip
    bad = []
    for r in rows:
        key = (r["session_key"], r["driver_number"], r["stint_number"])
        bad += [(*key, j) for j, _, f in r["targets"] if m5.get((*key, j)) != repr(f)]
    if bad:
        raise RuntimeError(f"B2 differs from M5 on {len(bad)} target rows, e.g. {bad[:3]}")
    return sum(len(r["targets"]) for r in rows)


def scored(rows: list[dict], w: float) -> dict[str, np.ndarray]:
    """One row per target lap: race, stint lap, observed and each model's forecast."""
    t = [(r, j, y, f) for r in rows for j, y, f in r["targets"]]
    return {
        "race": np.array([r["session_key"] for r, *_ in t]),
        "stint_lap": np.array([j for _, j, _, _ in t]),
        "observed": np.array([y for _, _, y, _ in t]),
        "B2": np.array([f for *_, f in t]),
        "naive": np.array([r["naive"] for r, *_ in t]),
        "shift": np.array([f + w * r["residual"] for r, _, _, f in t]),
        "shift_w1": np.array([f + r["residual"] for r, _, _, f in t]),
    }  # fmt: skip


def compare(s: dict[str, np.ndarray], k: int, w: float) -> list[dict]:
    """MAE per model and subset, paired MAE differences against B2 and against naive (race
    clusters, [metrics] settings), and mean error by stint lap."""
    mc = metrics.MetricsConfig.from_config()
    out = []
    for subset, top in SUBSETS.items():
        sel = s["stint_lap"] <= top
        err = {m: s[m][sel] - s["observed"][sel] for m in MODELS}
        for m in MODELS:
            row = {"k": k, "weight": w, "subset": subset, "model": m, "stint_lap": "",
                   "n": int(sel.sum()), "mae": float(np.mean(np.abs(err[m]))),
                   "mean_error": float(np.mean(err[m]))}  # fmt: skip
            for ref, name in (("B2", "b2"), ("naive", "naive")):
                if m != ref:
                    d = metrics.paired_mae_difference(
                        np.abs(err[m]), np.abs(err[ref]), s["race"][sel],
                        mc.bootstrap_samples, mc.bootstrap_seed, mc.ci_level)  # fmt: skip
                    row |= {f"diff_vs_{name}_{x}": d[x] for x in ("estimate", "lower", "upper")}
            out.append(row)
    for j in sorted(set(s["stint_lap"].tolist())):
        sel = s["stint_lap"] == j
        for m in MODELS:
            e = s[m][sel] - s["observed"][sel]
            out.append({"k": k, "weight": w, "subset": "by_stint_lap", "model": m,
                        "stint_lap": int(j), "n": int(sel.sum()),
                        "mae": float(np.mean(np.abs(e))),
                        "mean_error": float(np.mean(e))})  # fmt: skip
    return out


def verdict(rows: list[dict], k: int) -> dict:
    """docs/protocol_change.md: the shift passes if both upper bounds (k = 3, all targets) lie
    below 0."""
    r = next(x for x in rows if (x["k"], x["subset"], x["model"]) == (k, "all", "shift"))
    passes = r["diff_vs_b2_upper"] < 0 and r["diff_vs_naive_upper"] < 0
    return {"passes": passes, "row": r}


def run(season: int) -> dict:
    icfg = instint.InStintConfig.from_config()
    res: dict = {"season": season, "rows": [], "m5_rows": None}
    for k in (icfg.k, *icfg.k_descriptive):
        rows = origin_rows(season, k)
        if k == icfg.k:
            if season == 2024:
                res["m5_rows"] = check_m5(rows)
            res["set"] = {"laps": sum(len(r["targets"]) for r in rows), "origins": len(rows),
                          "races": len({r["session_key"] for r in rows})}  # fmt: skip
            print(f"common set (k = {k}): {res['set']}", flush=True)
        res["rows"] += compare(scored(rows, icfg.weights[k]), k, icfg.weights[k])
    res["verdict"] = verdict(res["rows"], icfg.k)
    return res


def _d(r: dict, ref: str) -> str:
    if f"diff_vs_{ref}_estimate" not in r:
        return "—"
    return (f"{r[f'diff_vs_{ref}_estimate']:+.4f} [{r[f'diff_vs_{ref}_lower']:+.4f}, "
            f"{r[f'diff_vs_{ref}_upper']:+.4f}]")  # fmt: skip


def write(res: dict, out_dir: Path) -> None:
    season, icfg = res["season"], instint.InStintConfig.from_config()
    name = f"instint_{season}"
    with (out_dir / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, CSV_COLUMNS)
        w.writeheader()
        w.writerows(res["rows"])
    n, v = res["set"], res["verdict"]
    by = {(r["k"], r["subset"], r["model"]): r for r in res["rows"] if r["stint_lap"] == ""}
    label = {"B2": "B2 (from the stint start)", "naive": "Naive in-stint",
             "shift": "B2 + level shift", "shift_w1": "B2 + unshrunk shift (w = 1)"}  # fmt: skip
    L = [
        f"# In-stint forecast on {season}",
        "",
        'Rule: [`docs/protocol_change.md`](../docs/protocol_change.md), "In-stint forecast". '
        f"Generated by `uv run f1-strategy instint --season {season}`; raw numbers in "
        f"[`{name}.csv`]({name}.csv).",
        "",
        f"- **Set (k = {icfg.k}):** {n['laps']:,} target laps, {n['origins']} origins, "
        f"{n['races']} dry races; targets after s₃ up to stint lap 15. Every model forecasts "
        "every row.",
        "- **Reproduction check against M5:** "
        + (
            f"B2 reproduces the M5 forecasts bit for bit on all {res['m5_rows']:,} target rows."
            if res["m5_rows"]
            else "none for this season."
        ),  # fmt: skip
        f"- **Weights:** w₃ = {icfg.weights[icfg.k]:.4f}, w₅ = {icfg.weights[5]:.4f}, fixed "
        "from 2023.",
        "- **Units:** seconds; error = forecast − actual, so a positive mean error means the "
        "forecast is too slow.",
        "- **Rule:** B2 + level shift passes if its paired MAE difference against B2 and "
        "against naive in-stint each have a 90 % race-cluster interval entirely below 0 (k = 3, "
        "all targets).",
        "",
    ]
    for k in (icfg.k, *icfg.k_descriptive):
        for subset, title in (("all", "all targets"), ("le10", "targets at stint laps ≤ 10")):
            tag = "decisive" if (k, subset) == (icfg.k, "all") else "descriptive"
            L += [f"## k = {k}, {title} ({tag})", "",
                  "| Model | n | MAE | Mean error | MAE − B2 [90 %] | MAE − naive [90 %] |",
                  "|---|---|---|---|---|---|"]  # fmt: skip
            for m in MODELS:
                r = by[(k, subset, m)]
                L.append(f"| {label[m]} | {r['n']:,} | {r['mae']:.4f} | {r['mean_error']:+.4f} "
                         f"| {_d(r, 'b2')} | {_d(r, 'naive')} |")  # fmt: skip
            L.append("")
    L += [f"## Mean error by stint lap (k = {icfg.k}, descriptive)", "",
          "| Stint lap | n | " + " | ".join(label[m] for m in MODELS) + " |",
          "|---|---|" + "---|" * len(MODELS)]  # fmt: skip
    lap = {(r["stint_lap"], r["model"]): r for r in res["rows"]
           if r["k"] == icfg.k and r["subset"] == "by_stint_lap"}  # fmt: skip
    for j in sorted({j for j, _ in lap}):
        cells = " | ".join(f"{lap[(j, m)]['mean_error']:+.3f}" for m in MODELS)
        L.append(f"| {j} | {lap[(j, 'B2')]['n']} | {cells} |")
    r = v["row"]
    L += ["", f"**Verdict:** B2 + level shift {'passes' if v['passes'] else 'does not pass'} on "
          f"{season}: MAE − B2 {_d(r, 'b2')}, MAE − naive {_d(r, 'naive')} (k = 3, all targets).",
          ""]  # fmt: skip
    (out_dir / f"{name}.md").write_text("\n".join(L))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="season_instint")
    p.add_argument("--weights", action="store_true", help="w_k and n from the weight season")
    args = p.parse_args(argv)
    if args.weights:
        icfg = instint.InStintConfig.from_config()
        for k in (icfg.k, *icfg.k_descriptive):
            w, n = weight(k)
            print(f"w{k} = {w!r}  (n = {n} origins, season {icfg.weight_season})")


if __name__ == "__main__":
    main()
