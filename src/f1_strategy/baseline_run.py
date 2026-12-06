"""First real 2024 run of B0, B1 and B2 (M5, S7), in the fixed order of D19:

a. forecasts of every rung for all 2024 eligible origins (walk-forward; 2023 is history
   only), with the per-window B2 fits (delta, d, g) and B1 used ages saved;
b. the one common scored set (D17);
c. the Δ_NI re-check on B2 against B1 (D19), before any other comparison;
d. metrics per rung, separate rows and paired race-cluster differences;
g. (S9) ``g`` per 2024 training window against the fuel reference, from the fits saved in
   stage a (no refit). Descriptive only; no action follows from it.
r. (S8) B2 + race forecasts on the S7 grid with the per-origin update log;
s. (S8) B2 + race on the S7 common scored set: the S7 tables, paired differences against
   B2, B1 and B0, rows split by update and start lap, and the update summary;
p. (S10) green-flag pit loss (D14) per 2024 race with enough own stops, beside the naive
   global median.

Each stage writes its outputs under ``reports/m5_baselines/`` and the next stage reads only
those files (and the scoring connection), so a stage never sees a later stage's numbers.
Scoring side: it reads targets and outcomes, so it lives outside ``forecast/`` (L11).
Descriptive only: no keep/drop verdict is computed (M6).

Run: ``uv run python -m f1_strategy.baseline_run {a,b,c,d,g,r,s,p}``.
"""

import argparse
import csv
import io
import json
import subprocess
import sys
import tomllib

import duckdb
import numpy as np

from f1_strategy import config
from f1_strategy.data import sql as sqlfiles
from f1_strategy.data.access import Access
from f1_strategy.forecast import harness, metrics, origins, scoring, support
from f1_strategy.forecast.b1 import B1
from f1_strategy.forecast.b2 import B2
from f1_strategy.forecast.b2race import B2Race, real_race_laps
from f1_strategy.forecast.baselines import B0
from f1_strategy.forecast.information import AsOf
from f1_strategy.forecast.pit_loss import PitLossConfig, PitLossReader, stop_losses

REPO = config.CONFIG_DIR.parent
OUT = REPO / config.load("data")["reports_dir"] / "m5_baselines"
DB_DIR = REPO / config.load("data")["db_dir"]
SEASON = 2024
MODELS = ("B0", "B1", "B2")
PAIRS = (("B1", "B0"), ("B2", "B1"), ("B2", "B0"))
KEY = scoring.KEY
FORECASTS = OUT / "forecasts_2024.csv"
SCORED = OUT / "scored_set_2024.csv"


def _dev_seasons() -> list[int]:
    s = config.load("evaluation")["splits"]
    return s["burn_in_seasons"] + s["development_seasons"]


def _access() -> Access:
    return Access("dev", DB_DIR, dev_seasons=_dev_seasons())


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def provenance() -> dict:
    """HEAD and whether tracked files are unmodified (the runner itself may be untracked)."""
    return {
        "head": _git("rev-parse", "HEAD"),
        # The tracked report outputs under reports/ are rewritten by the run itself.
        "tracked_tree_clean": _git(
            "status", "--porcelain", "--untracked-files=no", "--", ".", ":!reports"
        )
        == "",
        "runner_tracked": _git("ls-files", "src/f1_strategy/baseline_run.py") != "",
    }


def _dump(name: str, obj) -> None:
    (OUT / name).write_text(json.dumps(obj, indent=2, sort_keys=False, default=_json) + "\n")


def _load(name: str):
    path = OUT / name
    if not path.exists():
        raise SystemExit(f"{path.relative_to(REPO)} missing: run the earlier stage first")
    return json.loads(path.read_text())


def _json(x):
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, frozenset | set):
        return sorted(x)
    raise TypeError(type(x))


# Paths whose content determines the forecasts and the metrics.
MODEL_PATHS = ("src/f1_strategy/forecast", "src/f1_strategy/data", "src/f1_strategy/simulation",
               "config")  # fmt: skip


# Added after stage a for B2 + race (S8) and pit loss (S10) and allowed to differ from stage
# a's commit: they do not enter B0, B1, B2 or the metrics.
B2RACE_PATHS = {
    "src/f1_strategy/forecast/b2race.py",
    "src/f1_strategy/forecast/pit_loss.py",
    "src/f1_strategy/data/sql/pit_loss_own_stops.sql",
    "src/f1_strategy/data/sql/pit_loss_own_laps.sql",
}
B2RACE_CONFIG_SECTIONS = {"race_update_check", "pit_loss_check"}
# The M6 specification (M6-S0a/S0b) and its lock file: no M5 stage reads them, so they may
# differ from stage a's commit.
M6_CONFIG_SECTIONS = {
    "config/model.toml": {"features", "gam", "gbm", "gam_check", "gbm_check"},
    "config/evaluation.toml": {"d9", "diagnostics", "conformal"},
}
M6_PATHS = {"config/m6_locks.toml"}
IGNORED_SECTIONS = {
    "config/model.toml": B2RACE_CONFIG_SECTIONS | M6_CONFIG_SECTIONS["config/model.toml"],
    "config/evaluation.toml": M6_CONFIG_SECTIONS["config/evaluation.toml"],
}


def _changed_since(base: str) -> list[str]:
    """Model, data, metric and config paths changed since ``base``, apart from the B2 + race
    module and config sections that only B2 + race reads, and the M6 specification."""
    changed = set(_git("diff", "--name-only", base, "--", *MODEL_PATHS).split())
    changed -= B2RACE_PATHS | M6_PATHS
    for toml, ignored in IGNORED_SECTIONS.items():
        if toml in changed:
            old = tomllib.loads(_git("show", f"{base}:{toml}"))
            new = tomllib.loads((REPO / toml).read_text())
            if {k: v for k, v in old.items() if k not in ignored} == {
                k: v for k, v in new.items() if k not in ignored
            }:
                changed.discard(toml)
    return sorted(changed)


def _check_head(stage: str) -> dict:
    """Stages a, r and s need a clean tracked tree. Stages after a may run on a later commit
    only if the model, data, metric and config code are unchanged since stage a's commit,
    apart from the B2 + race additions."""
    prov = provenance()
    if stage in ("a", "r", "s", "p") and not prov["tracked_tree_clean"]:
        raise SystemExit(f"stage {stage} needs a clean tracked tree")
    if stage != "a":
        base = _load("stage_a.json")["provenance"]["head"]
        changed = _changed_since(base)
        if changed or _git("status", "--porcelain", "--untracked-files=no", "--", *MODEL_PATHS):
            raise SystemExit(f"model, metric or config code changed since {base[:7]}: {changed}")
    return prov


# --- a. forecasts ---------------------------------------------------------------------------


def b2_history(history_at, b2: B2, races) -> dict[int, dict]:
    """Per race: the number of earlier dry races in its training history (the races of its B2
    fit) and whether the B2 fit exists."""
    out = {}
    for sk in races:
        hist = history_at(sk)
        out[int(sk)] = {
            "history_races": len(set(hist.laps["session_key"].tolist())),
            "b2_fit": b2.fit(hist) is not None,
        }
    return out


def compute_stage_a() -> dict:
    """The S7 forecasts, B2 fits and B1 used ages (no guard, no output); shared by stage a and
    M6 stages s6 and s7. The grid holds every development season; stage a keeps 2024, s7 the
    2023 rows, with ``b2_burn_in`` (``b2_history`` of each earlier-season race)."""
    cfg = origins.OriginConfig.from_config()
    acc_s = _access()
    try:
        frame = scoring.origin_frame(acc_s)  # origin keys and t0 only
    finally:
        acc_s.close()
    acc = _access()
    try:
        info = AsOf(acc)
        table = origins.origin_table(info, frame, cfg)
        noms = support.nominations(info)
        history_at = harness.real_history_at(info, cfg.first_training_race_lap)
        b1, b2 = B1(nominations=noms), B2(nominations=noms)
        grid, out = harness.run(table, history_at, [B0(), b1, b2], cfg.max_stint_lap)
        unsupported = support.unsupported_origins(
            table, history_at, b2.cfg.reference_age, b2.cfg.support
        )
        races = list(dict.fromkeys(
            int(sk) for sk, y in zip(table["session_key"], table["season"], strict=True)
            if int(y) == SEASON
        ))  # fmt: skip
        fits_b2, used_b1 = {}, {}
        for sk in races:
            hist = history_at(sk)
            f2, f1 = b2.fit(hist), b1.fit(hist)
            fits_b2[sk] = None if f2 is None else {
                "compounds": f2.compounds, "delta": f2.delta, "d": f2.d, "g": f2.g,
                "scale": f2.scale, "iterations": f2.iterations,
                "supported": sorted(f2.supported), "n_training_races": len(f2.races),
            }  # fmt: skip
            used_b1[sk] = None if f1 is None else {c: list(a) for c, a in f1.used.items()}
        burn_in = b2_history(history_at, b2, dict.fromkeys(
            int(sk) for sk, y in zip(table["session_key"], table["season"], strict=True)
            if int(y) != SEASON
        ))  # fmt: skip
    finally:
        acc.close()

    sel = (grid["season"].astype(int) == SEASON) & grid["eligible"].astype(bool)
    unsup_row = unsupported[grid["origin_row"]]
    capped = np.zeros(len(sel), dtype=bool)
    for k in np.flatnonzero(sel):
        used = used_b1[int(grid["session_key"][k])] or {}
        ages = used.get(str(grid["compound_code"][k]))
        capped[k] = bool(ages) and int(grid["tyre_age"][k]) > max(ages)
    return {"grid": grid, "out": out, "sel": sel, "unsup_row": unsup_row, "capped": capped,
            "races": races, "fits_b2": fits_b2, "used_b1": used_b1,
            "b2_burn_in": burn_in}  # fmt: skip


def _json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=False, default=_json) + "\n").encode()


def stage_a_files(res: dict) -> dict[str, bytes]:
    """The bytes of stage a's pinned outputs, by file name."""
    grid, out, sel = res["grid"], res["out"], res["sel"]
    cols = [*KEY, "stint_lap", "lap_number", "tyre_age", "compound_code", "lap_start",
            "tyre_age_at_start", "late_origin", "mu_fallback"]  # fmt: skip
    buf = io.StringIO(newline="")
    w = csv.writer(buf)
    w.writerow([*cols, "unsupported", "b1_capped", *MODELS])
    for k in np.flatnonzero(sel):
        w.writerow(
            [grid[c][k] for c in cols]
            + [bool(res["unsup_row"][k]), bool(res["capped"][k])]
            + [repr(float(out[m][k])) for m in MODELS]
        )
    return {
        FORECASTS.name: buf.getvalue().encode(),
        "b2_fits_2024.json": _json_bytes(res["fits_b2"]),  # g is reported only in S9
        "b1_used_ages_2024.json": _json_bytes(res["used_b1"]),
    }


def stage_a() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prov = _check_head("a")
    res = compute_stage_a()
    for name, data in stage_a_files(res).items():
        (OUT / name).write_bytes(data)
    grid, out, sel = res["grid"], res["out"], res["sel"]
    races, fits_b2 = res["races"], res["fits_b2"]
    unsup_row, capped = res["unsup_row"], res["capped"]
    _dump(
        "stage_a.json",
        {
            "provenance": prov,
            "races": len(races),
            "grid_rows": int(sel.sum()),
            "origins": int(len({tuple(grid[c][k] for c in KEY) for k in np.flatnonzero(sel)})),
            "finite_rows": {m: int(np.isfinite(out[m][sel]).sum()) for m in MODELS},
            "b2_fit_missing_races": [sk for sk, f in fits_b2.items() if f is None],
            "unsupported_origins": sorted(
                {tuple(int(grid[c][k]) for c in KEY) for k in np.flatnonzero(sel & unsup_row)}
            ),
            "b1_capped_rows": int(capped[sel].sum()),
        },
    )
    print(f"stage a: {int(sel.sum())} grid rows, outputs in {OUT.relative_to(REPO)}")


# --- b. common scored set -------------------------------------------------------------------


def _read_forecasts() -> dict[str, np.ndarray]:
    with FORECASTS.open() as f:
        rows = list(csv.DictReader(f))
    ints = (*KEY, "stint_lap", "lap_number", "tyre_age", "lap_start", "tyre_age_at_start")
    out = {c: np.array([int(r[c]) for r in rows]) for c in ints}
    out["compound_code"] = np.array([r["compound_code"] for r in rows])
    for c in ("late_origin", "mu_fallback", "unsupported", "b1_capped"):
        out[c] = np.array([r[c] == "True" for r in rows])
    for m in MODELS:
        out[m] = np.array([float(r[m]) for r in rows])
    return out


def stage_b() -> None:
    _check_head("b")
    fc = _read_forecasts()
    max_lap = config.load("evaluation")["forecast"]["max_stint_lap"]
    horizons = config.load("evaluation")["forecast"]["horizons"]
    acc = _access()
    try:
        outcome = scoring.outcomes(acc)
        target = scoring.targets(acc, max_lap)
    finally:
        acc.close()
    season_o = outcome["season"].astype(int) == SEASON
    outcome = {c: v[season_o] for c, v in outcome.items()}
    season_t = target["season"].astype(int) == SEASON
    target = {c: v[season_t] for c, v in target.items()}
    okey = list(zip(*(outcome[c].astype(int) for c in KEY), strict=True))
    info = {k: i for i, k in enumerate(okey)}
    eligible = {tuple(int(x) for x in k) for k in zip(*(fc[c] for c in KEY), strict=True)}
    dry = outcome["dry"].astype(bool)
    pop = {k for k, d in zip(okey, dry, strict=True) if d and k in eligible}

    grid = {c: fc[c] for c in (*KEY, "stint_lap")}
    gi, ti = scoring.align(grid, target)
    tkeys = list(zip(*(target[c].astype(int) for c in KEY), strict=True))
    in_pop_t = np.array([k in pop for k in tkeys])
    in_pop_ti = in_pop_t[ti]
    gi, ti = gi[in_pop_ti], ti[in_pop_ti]
    finite = {m: np.isfinite(fc[m][gi]) for m in MODELS}
    common = metrics.common_set(*(fc[m][gi] for m in MODELS))
    dropped = {
        m: sorted({tkeys[t] for t, f in zip(ti, finite[m], strict=True) if not f}) for m in MODELS
    }
    unaligned = int(in_pop_t.sum() - in_pop_ti.sum())

    with SCORED.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([*KEY, "stint_lap", "observed", "end_type", "race_eligible", "reached_5",
                    "reached_10", "reached_15", "late_origin", "mu_fallback", "unsupported",
                    "b1_capped", *MODELS])  # fmt: skip
        for g, t in zip(gi[common], ti[common], strict=True):
            o = info[tkeys[t]]
            w.writerow(
                [*tkeys[t], int(target["stint_lap"][t]), repr(float(target["lap_duration"][t])),
                 outcome["end_type"][o], bool(outcome["race_eligible"][o])]
                + [int(outcome["stint_len"][o]) >= h for h in (5, 10, 15)]
                + [bool(fc[c][g]) for c in ("late_origin", "mu_fallback", "unsupported",
                                            "b1_capped")]
                + [repr(float(fc[m][g])) for m in MODELS]
            )  # fmt: skip

    pop_idx = np.array([info[k] for k in sorted(pop)])
    pop_out = {c: v[pop_idx] for c, v in outcome.items()}
    pop_tgt = {c: v[in_pop_t] for c, v in target.items()}
    cov = scoring.coverage(pop_out, pop_tgt, horizons)
    scored_origins = {tkeys[t] for t in ti[common]}
    _dump(
        "stage_b.json",
        {
            "origins_2024": len(okey),
            "eligible_origins_2024": len(eligible),
            "eligible_origins_in_non_dry_races": len(eligible - pop),
            "population_origins": len(pop),
            "population_origins_without_clean_target": len(pop) - len({tkeys[t] for t in ti}),
            "population_target_laps": int(in_pop_t.sum()),
            "target_laps_without_grid_row": unaligned,
            "target_laps_with_forecast": {m: int(finite[m].sum()) for m in MODELS},
            "dropped_target_laps_by_model": {m: int((~finite[m]).sum()) for m in MODELS},
            "dropped_origins_by_model": dropped,
            "common_set_target_laps": int(common.sum()),
            "common_set_origins": len(scored_origins),
            "common_set_races": len({k[0] for k in scored_origins}),
            "common_set_laps_at_h": {
                h: int((target["stint_lap"][ti[common]] <= h).sum()) for h in horizons
            },
            "coverage": {h: float(cov[f"coverage_{h}"].mean()) for h in horizons},
            "reached": {h: float(cov[f"reached_{h}"].mean()) for h in horizons},
        },
    )
    print(f"stage b: common set {int(common.sum())} target laps, {len(scored_origins)} origins")


# --- shared reader for c and d --------------------------------------------------------------


def _read_scored() -> dict[str, np.ndarray]:
    with SCORED.open() as f:
        rows = list(csv.DictReader(f))
    out = {c: np.array([int(r[c]) for r in rows]) for c in (*KEY, "stint_lap")}
    out["observed"] = np.array([float(r["observed"]) for r in rows])
    out["end_type"] = np.array([r["end_type"] for r in rows])
    for c in ("race_eligible", "reached_5", "reached_10", "reached_15", "late_origin",
              "mu_fallback", "unsupported", "b1_capped"):  # fmt: skip
        out[c] = np.array([r[c] == "True" for r in rows])
    for m in MODELS:
        out[m] = np.array([float(r[m]) for r in rows])
    # Integer origin ids: the metric helpers sort and difference them.
    keys = np.column_stack([out[k] for k in KEY])
    out["origin"] = np.unique(keys, axis=0, return_inverse=True)[1].ravel()
    out["race"] = out["session_key"]
    return out


# --- c. Δ_NI re-check (D19) -----------------------------------------------------------------


def stage_c() -> None:
    _check_head("c")
    _load("stage_b.json")
    s = _read_scored()
    mc = metrics.MetricsConfig.from_config()
    sd = {}
    for h in mc.noninferiority_horizons:
        m = s["stint_lap"] <= h
        d = metrics.paired_mae_difference(
            np.abs(s["B2"][m] - s["observed"][m]),
            np.abs(s["B1"][m] - s["observed"][m]),
            s["race"][m],
            mc.bootstrap_samples,
            mc.bootstrap_seed,
            mc.ci_level,
        )
        sd[h] = d["sd"]  # the estimate is reported only in stage d
    check = metrics.noninferiority_check(
        sd, mc.noninferiority_margin, mc.ci_level, mc.noninferiority_power
    )
    check["required_sd_max"] = mc.noninferiority_margin / check["z"]
    check["pair"] = "B2 vs B1"
    _dump("stage_c.json", check)
    label = "adequately powered" if check["powered"] else "underpowered"
    print(f"stage c: max SD {check['max_sd']:.4f} s, z*SD {check['z'] * check['max_sd']:.4f} s"
          f" vs margin {check['margin']} s: {label}")  # fmt: skip


# --- d. metrics -----------------------------------------------------------------------------


def _pooled_rows(s, mask, mc, models=MODELS) -> dict:
    res = {"origins": int(np.unique(s["origin"][mask]).size), "laps": int(mask.sum())}
    for m in models:
        e = (s[m] - s["observed"])[mask]
        sl = s["stint_lap"][mask]
        res[m] = {}
        for h in mc.horizons:
            if (sl <= h).any():
                mae, rmse, n = metrics.pooled(e, sl, h)
                res[m][h] = {"mae": mae, "rmse": rmse, "n": n}
            else:
                res[m][h] = {"mae": None, "rmse": None, "n": 0}
    return res


def _summary(err: np.ndarray, race: np.ndarray, mc) -> dict:
    if err.size == 0:
        return {"n": 0}
    est, lo, hi, sd = metrics.race_cluster_mae(
        err, race, mc.bootstrap_samples, mc.bootstrap_seed, mc.ci_level
    )
    return {
        "n": int(err.size), "mean": est, "lower": lo, "upper": hi, "sd": sd,
        "median": float(np.median(err)), "mae": float(np.abs(err).mean()),
    }  # fmt: skip


def _model_metrics(s, m: str, mc) -> dict:
    """Every per-model table of the report (D17) for model ``m`` on the scored rows ``s``."""
    sl, obs, race = s["stint_lap"], s["observed"], s["race"]
    race_of = {o: r for o, r in zip(s["origin"], race, strict=True)}
    e = s[m] - obs
    r = {"pooled": {}, "origin_weighted_mae": {}}
    for h in mc.horizons:
        mae, rmse, n = metrics.pooled(e, sl, h)
        k = sl <= h
        est, lo, hi, sd = metrics.race_cluster_mae(
            np.abs(e[k]), race[k], mc.bootstrap_samples, mc.bootstrap_seed, mc.ci_level
        )
        r["pooled"][h] = {"mae": mae, "mae_lower": lo, "mae_upper": hi, "mae_sd": sd,
                          "rmse": rmse, "n": n}  # fmt: skip
        r["origin_weighted_mae"][h] = metrics.origin_weighted_mae(e, s["origin"], sl, h)
    bl = metrics.by_stint_lap(e, sl, mc.max_stint_lap)
    r["by_stint_lap"] = {int(j): {"n": int(n), "mae": float(a), "rmse": float(b)}
                         for j, n, a, b in zip(bl["stint_lap"], bl["n"], bl["mae"],
                                               bl["rmse"], strict=True)}  # fmt: skip
    ps = metrics.post_stop_error(
        s[m], obs, s["origin"], sl,
        mc.post_stop_laps, mc.post_stop_min_laps, mc.post_stop_max_stint_lap,
    )  # fmt: skip
    r["post_stop"] = _summary(ps["error"], np.array([race_of[o] for o in ps["origin"]]), mc)
    dg = metrics.degradation_error(s[m], obs, s["origin"], sl, mc.slope_min_laps)
    r["degradation_slope"] = _summary(dg["error"], np.array([race_of[o] for o in dg["origin"]]), mc)
    r["censoring"] = {
        h: metrics.censoring_diagnostic(
            e, s["origin"], sl, s["end_type"], s[f"reached_{h}"], h, mc.censoring_window
        )
        for h in mc.horizons
    }
    return r


def _signed_by_race(err: np.ndarray, race: np.ndarray) -> dict:
    """Distribution of the per-race mean signed error."""
    races = np.unique(race)
    per_race = np.array([np.mean(err[race == r]) for r in races])
    return {
        "per_race": {int(r): float(v) for r, v in zip(races, per_race, strict=True)},
        "quantiles": {
            q: float(np.quantile(per_race, q)) for q in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1)
        },  # fmt: skip
        "mean_of_race_means": float(per_race.mean()),
        "sd_of_race_means": float(per_race.std(ddof=1)),
        "races_negative": int((per_race < 0).sum()),
        "races": int(races.size),
    }


def stage_d() -> None:
    _check_head("d")
    stage_b = _load("stage_b.json")
    stage_c = _load("stage_c.json")
    s = _read_scored()
    mc = metrics.MetricsConfig.from_config()
    sl, obs, race = s["stint_lap"], s["observed"], s["race"]
    err = {m: s[m] - obs for m in MODELS}
    res: dict = {"models": {}, "paired": {}, "rows": {}}

    for m in MODELS:
        res["models"][m] = _model_metrics(s, m, mc)

    for a, b in PAIRS:
        res["paired"][f"{a}-{b}"] = {
            h: metrics.paired_mae_difference(
                np.abs(err[a][sl <= h]), np.abs(err[b][sl <= h]), race[sl <= h],
                mc.bootstrap_samples, mc.bootstrap_seed, mc.ci_level,
            )
            for h in mc.horizons
        }  # fmt: skip

    all_rows = np.ones(sl.size, dtype=bool)
    groups = {
        "all": all_rows,
        "late_origin": s["late_origin"],
        "not_late_origin": ~s["late_origin"],
        "mu_fallback": s["mu_fallback"],
        "not_mu_fallback": ~s["mu_fallback"],
        "unsupported_compound": s["unsupported"],
        "strategy_eligible_races": s["race_eligible"],
        "b1_capped_laps": s["b1_capped"],
    }
    res["rows"] = {g: _pooled_rows(s, mk, mc) for g, mk in groups.items()}
    res["by_end_type"] = {et: _pooled_rows(s, s["end_type"] == et, mc) for et in scoring.END_TYPES}
    res["unsupported_origins"] = sorted(
        {tuple(int(s[k][i]) for k in KEY) for i in np.flatnonzero(s["unsupported"])}
    )
    res["stage_b"], res["stage_c"] = stage_b, stage_c
    res["signed_by_stint_lap"] = {
        m: {int(j): float(np.mean(err[m][sl == j])) for j in np.unique(sl)} for m in MODELS
    }
    res["b2_signed_by_race"] = _signed_by_race(err["B2"], race)
    res["provenance"] = _load("stage_a.json")["provenance"]
    res["report_provenance"] = provenance()
    res["metrics_config"] = mc.__dict__
    _dump("results.json", res)
    _write_report(res)
    print(f"stage d: report at {(OUT.parent / 'm5_baselines.md').relative_to(REPO)}")


def _int_keys(x):
    """Undo JSON's string keys for integer keys (horizons, stint laps, races)."""
    if isinstance(x, dict):
        return {int(k) if isinstance(k, str) and k.isdigit() else k: _int_keys(v)
                for k, v in x.items()}  # fmt: skip
    if isinstance(x, list):
        return [_int_keys(v) for v in x]
    return x


def _write_report(res: dict) -> None:
    """Render from the saved form of the results, so stage d and later stages agree."""
    res = _int_keys(json.loads(json.dumps(res, default=_json)))
    g = _load("g_vs_fuel.json") if (OUT / "g_vs_fuel.json").exists() else None
    (OUT.parent / "m5_baselines.md").write_text(render(res, _load("stage_a.json"), g))


# --- g. common trend against the fuel reference (S9) ----------------------------------------


def stage_g() -> None:
    """``g`` of each 2024 window's B2 fit (saved in stage a) against the fuel reference
    (docs/common_trend.md). Reads no data and fits nothing."""
    prov = _check_head("g")
    # Season order = history size (every dry race adds one); windows with equal history
    # (a race that is not dry in between) share the same training races and the same fit.
    fits = sorted(_load("b2_fits_2024.json").items(), key=lambda kv: kv[1]["n_training_races"])
    ct = config.load("model")["common_trend"]
    lo, hi, med = ct["fuel_gain_min"], ct["fuel_gain_max"], ct["fuel_gain_median"]
    windows, prev = [], None
    for sk, f in fits:
        g = f["g"]
        windows.append({
            "session_key": int(sk), "training_races": f["n_training_races"], "g": g,
            "step": None if prev is None else g - prev,
            "in_fuel_range": lo <= g <= hi, "minus_fuel_median": g - med,
        })  # fmt: skip
        prev = g
    gs = np.array([w["g"] for w in windows])
    steps = np.diff(gs)
    n2 = json.loads((REPO / "notebooks/results/N2.json").read_text())
    _dump(
        "g_vs_fuel.json",
        {
            "provenance": prov,
            "fuel_reference": {"min": lo, "max": hi, "median": med},
            "windows": windows,
            "summary": {
                "windows": len(windows),
                "in_fuel_range": int(sum(w["in_fuel_range"] for w in windows)),
                "min": float(gs.min()),
                "median": float(np.median(gs)),
                "max": float(gs.max()),
                "first": float(gs[0]),
                "last": float(gs[-1]),
                "last_minus_first": float(gs[-1] - gs[0]),
                "max_abs_step": float(np.abs(steps).max()),
                "median_abs_step": float(np.median(np.abs(steps))),
                "abs_step_first_half": float(np.abs(steps[: steps.size // 2]).mean()),
                "abs_step_second_half": float(np.abs(steps[steps.size // 2 :]).mean()),
            },  # fmt: skip
            "context_N2_per_race_median_first_lap_6": n2["g_median_by_first_training_lap"]["6"],
        },
    )
    res = _load("results.json")
    res["report_provenance"] = prov  # the report is re-rendered by this commit's runner
    _dump("results.json", res)
    _write_report(res)
    print(f"stage g: {len(windows)} windows, report updated")


# --- r, s. B2 + race on the S7 grid and scored set (S8) ------------------------------------

B2RACE = "B2_race"
B2RACE_FORECASTS = OUT / "b2race_forecasts_2024.csv"
START_BANDS = ((1, 15), (16, 30), (31, 45), (46, 10**6))
KINDS = ("delta", "d", "g")


def _band(lap_start: int) -> str:
    for a, b in START_BANDS:
        if a <= lap_start <= b:
            return f"{a}-{b}" if b < 10**6 else f"{a}+"
    raise ValueError(lap_start)


def stage_r() -> None:
    """a. B2 + race forecasts for every 2024 eligible origin (the S7 grid) and the per-origin
    update log. Where nothing is updated, B2 + race must equal S7's B2 bit for bit."""
    prov = _check_head("r")
    cfg = origins.OriginConfig.from_config()
    acc_s = _access()
    try:
        frame = scoring.origin_frame(acc_s)  # origin keys and t0 only
    finally:
        acc_s.close()
    frame = {c: v[frame["season"].astype(int) == SEASON] for c, v in frame.items()}
    acc = _access()
    try:
        info = AsOf(acc)
        table = origins.origin_table(info, frame, cfg)
        model = B2Race(
            real_race_laps(info, cfg.first_training_race_lap),
            nominations=support.nominations(info),
        )
        history_at = harness.real_history_at(info, cfg.first_training_race_lap)
        grid, out = harness.run(table, history_at, [model], cfg.max_stint_lap)
    finally:
        acc.close()
    log = {tuple(int(u[c]) for c in KEY): u for u in model.updates}
    sel = grid["eligible"].astype(bool)
    s7 = _read_forecasts()
    s7_b2 = {
        (*k, j): v
        for *k, j, v in zip(*(s7[c] for c in KEY), s7["stint_lap"], s7["B2"], strict=True)
    }
    mismatch = []
    with B2RACE_FORECASTS.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([*KEY, "stint_lap", "lap_start", "any_update", B2RACE])
        for k in np.flatnonzero(sel):
            key = tuple(int(grid[c][k]) for c in KEY)
            updated = "updated" in log[key]["status"].values()
            v = float(out[B2RACE][k])
            if not updated and v != s7_b2[(*key, int(grid["stint_lap"][k]))]:
                mismatch.append(key)
            w.writerow([*key, int(grid["stint_lap"][k]), int(grid["lap_start"][k]), updated,
                        repr(v)])  # fmt: skip
    _dump(
        "b2race_updates_2024.json",
        {
            "origins": [
                {"key": list(k), "lap_start": int(u["lap_start"]), "status": u["status"],
                 "values": u["values"]}
                for k, u in log.items()
            ],
            "fits": {f"{r}:{o}": n for (r, o), n in sorted(model.fit_log.items())},
        },
    )  # fmt: skip
    _dump(
        "stage_r.json",
        {
            "provenance": prov,
            "grid_rows": int(sel.sum()),
            "origins": len(log),
            "finite_rows": int(np.isfinite(out[B2RACE][sel]).sum()),
            "no_update_rows_differing_from_s7_b2": len(mismatch),
        },
    )
    if mismatch:
        raise SystemExit(f"B2 + race differs from S7's B2 without an update: {mismatch[:5]}")
    print(f"stage r: {int(sel.sum())} grid rows, {len(log)} origins")


def _update_summary(log: list[dict]) -> dict:
    """f. Rates by parameter kind and start-lap band, and blocking reasons."""
    out: dict = {"origins": len(log)}
    out["origins_any_update"] = sum("updated" in o["status"].values() for o in log)
    out["origins_without_current_race_laps"] = sum(not o["status"] for o in log)
    for kind in KINDS:
        stat = [(o, s) for o in log for key, s in o["status"].items() if key.split(":")[0] == kind]
        reasons: dict[str, int] = {}
        for _, s in stat:
            reasons[s] = reasons.get(s, 0) + 1
        out[kind] = {
            "parameters": len(stat),
            "updated": reasons.get("updated", 0),
            "origins_with_update": len({id(o) for o, s in stat if s == "updated"}),
            "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
        }
    bands: dict = {}
    for o in log:
        b = bands.setdefault(
            _band(o["lap_start"]), {"origins": 0, "any": 0, **dict.fromkeys(KINDS, 0)}
        )
        b["origins"] += 1
        b["any"] += "updated" in o["status"].values()
        for kind in KINDS:
            b[kind] += any(
                k.split(":")[0] == kind and s == "updated" for k, s in o["status"].items()
            )
    out["by_start_band"] = {f"{a}-{b}" if b < 10**6 else f"{a}+": bands.get(
        f"{a}-{b}" if b < 10**6 else f"{a}+") for a, b in START_BANDS}  # fmt: skip
    return out


def stage_s() -> None:
    """b-f. B2 + race on the S7 common scored set."""
    prov = _check_head("s")
    _load("stage_r.json")
    s = _read_scored()
    with B2RACE_FORECASTS.open() as f:
        rows = list(csv.DictReader(f))
    fc = {
        (*(int(r[c]) for c in KEY), int(r["stint_lap"])): (
            float(r[B2RACE]),
            int(r["lap_start"]),
            r["any_update"] == "True",
        )
        for r in rows
    }
    keys = list(zip(*(s[c] for c in KEY), s["stint_lap"], strict=True))
    missing = [k for k in keys if k not in fc]
    s[B2RACE] = np.array([fc[k][0] if k in fc else np.nan for k in keys])
    s["lap_start"] = np.array([fc[k][1] if k in fc else -1 for k in keys])
    s["any_update"] = np.array([fc[k][2] if k in fc else False for k in keys])
    finite = np.isfinite(s[B2RACE])
    common = {
        "s7_target_laps": int(len(keys)),
        "s7_origins": int(np.unique(s["origin"]).size),
        "rows_without_b2race_grid_row": len(missing),
        "rows_without_finite_b2race": int((~finite).sum()),
        "unchanged": bool(finite.all() and not missing),
    }
    if not common["unchanged"]:
        _dump("b2race_results.json", {"common_set": common, "provenance": prov})
        raise SystemExit(f"the B2 + race scored set differs from S7's: {common}")

    mc = metrics.MetricsConfig.from_config()
    sl, race = s["stint_lap"], s["race"]
    models = (*MODELS, B2RACE)
    err = {m: s[m] - s["observed"] for m in models}
    res: dict = {"common_set": common, "metrics": _model_metrics(s, B2RACE, mc)}
    res["signed_by_stint_lap"] = {int(j): float(np.mean(err[B2RACE][sl == j])) for j in
                                  np.unique(sl)}  # fmt: skip
    res["signed_by_race"] = _signed_by_race(err[B2RACE], race)
    res["paired"] = {
        f"{B2RACE}-{b}": {
            h: metrics.paired_mae_difference(
                np.abs(err[B2RACE][sl <= h]), np.abs(err[b][sl <= h]), race[sl <= h],
                mc.bootstrap_samples, mc.bootstrap_seed, mc.ci_level,
            )
            for h in mc.horizons
        }
        for b in ("B2", "B1", "B0")
    }  # fmt: skip
    groups = {
        "all": np.ones(sl.size, dtype=bool),
        "late_origin": s["late_origin"],
        "not_late_origin": ~s["late_origin"],
        "mu_fallback": s["mu_fallback"],
        "not_mu_fallback": ~s["mu_fallback"],
        "unsupported_compound": s["unsupported"],
        "strategy_eligible_races": s["race_eligible"],
        "b1_capped_laps": s["b1_capped"],
    }
    res["rows"] = {g: _pooled_rows(s, m, mc, models) for g, m in groups.items()}
    res["by_end_type"] = {
        et: _pooled_rows(s, s["end_type"] == et, mc, models) for et in scoring.END_TYPES
    }
    split = {"any_update": s["any_update"], "no_update": ~s["any_update"]}
    split |= {_band(a): (s["lap_start"] >= a) & (s["lap_start"] <= b) for a, b in START_BANDS}
    res["split_rows"] = {g: _pooled_rows(s, m, mc, models) for g, m in split.items()}
    no_upd = ~s["any_update"]
    res["no_update_equals_b2"] = bool(np.array_equal(s[B2RACE][no_upd], s["B2"][no_upd]))
    log = _load("b2race_updates_2024.json")
    res["updates_all_eligible"] = _update_summary(log["origins"])
    scored = {tuple(int(x) for x in k[:3]) for k in keys}
    res["updates_scored"] = _update_summary(
        [o for o in log["origins"] if tuple(o["key"]) in scored]
    )
    res["fits"] = log["fits"]
    res["provenance"] = prov
    res["stage_r_provenance"] = _load("stage_r.json")["provenance"]
    _dump("b2race_results.json", res)
    allres = _load("results.json")
    allres["b2_race"] = res
    allres["report_provenance"] = prov
    _dump("results.json", allres)
    _write_report(allres)
    print(f"stage s: {common['s7_target_laps']} laps scored, report updated")


# --- p. green-flag pit loss on 2024 (S10, D14) ----------------------------------------------


def _own_pit_tables(acc: Access, season: int):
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


def _lowest_stop(acc: Access, stops, laps, loss, cfg: PitLossConfig) -> dict:
    """Descriptive detail of the stop with the lowest loss: both sides, the reference laps
    against the field median at the same race lap, and the classification of the lap before
    the in-lap window."""
    k = int(np.nanargmin(loss))
    sk, drv, a, b = (int(stops[c][k]) for c in ("session_key", "driver_number", "in_lap",
                                                  "out_lap"))  # fmt: skip
    m = laps["session_key"].astype(int) == sk
    lap_no, dur = laps["lap_number"][m].astype(int), laps["lap_duration"][m]
    mine = m & (laps["driver_number"].astype(int) == drv)
    row = {int(n): i for n, i in zip(laps["lap_number"][mine], np.flatnonzero(mine), strict=True)}

    def side(pit, offsets):
        stint = laps["stint_number"][row[pit]]
        refs = [pit + o for o in offsets if (pit + o) in row and laps["clean"][row[pit + o]]
                and laps["stint_number"][row[pit + o]] == stint]  # fmt: skip
        times = [float(laps["lap_duration"][row[n]]) for n in refs]
        field = [float(np.median([float(x) for x, n2 in zip(dur, lap_no, strict=True)
                                  if n2 == n and x is not None])) for n in refs]  # fmt: skip
        pit_time = float(laps["lap_duration"][row[pit]])
        return {"pit_lap": pit, "pit_time": pit_time, "reference_laps": refs,
                "reference_times": times, "field_medians": field,
                "contribution": pit_time - float(np.mean(times))}  # fmt: skip

    w = cfg.reference_laps
    before = side(a, range(-1, -w - 1, -1))
    after = side(b, range(1, w + 1))
    first_ref = min(before["reference_laps"])
    reason = acc.con.sql(
        "SELECT exclusion_reason FROM laps_final WHERE session_key = $s AND driver_number = $d "
        "AND lap_number = $n", params={"s": sk, "d": drv, "n": first_ref - 1},
    ).fetchall()  # fmt: skip
    return {"session_key": sk, "driver_number": drv, "loss": float(loss[k]), "in_lap": before,
            "out_lap": after, "lap_before_window": first_ref - 1,
            "lap_before_window_reason": reason[0][0] if reason else None}  # fmt: skip


def _error_summary(err: list[float]) -> dict:
    e = np.array(err, dtype=float)
    if not e.size:
        return {"races": 0}
    return {"races": int(e.size), "mean": float(e.mean()), "median": float(np.median(e)),
            "mae": float(np.abs(e).mean())}  # fmt: skip


def stage_p() -> None:
    """Per 2024 race with at least ``min_stops_for_error`` usable own stops: the D14 estimate
    (same-circuit or global), the race's own median, the error, and the naive global-median
    error beside it. Descriptive only."""
    prov = _check_head("p")
    pcfg = PitLossConfig.from_config()
    min_stops = config.load("model")["pit_loss"]["min_stops_for_error"]
    acc = _access()
    try:
        info = AsOf(acc)
        reader = PitLossReader(info, pcfg)
        races = [
            int(sk)
            for sk, _ in info.reference("sessions")
            .filter("session_name = 'Race'")
            .filter(duckdb.ColumnExpression("year") == duckdb.ConstantExpression(SEASON))
            .project("session_key, date_start")
            .order("date_start")
            .fetchall()
        ]
        est = {sk: reader.estimate_for(sk) for sk in races}
        circuit = {sk: reader.circuit.get(sk) for sk in races}
    finally:
        acc.close()
    acc = _access()
    try:
        stops, laps = _own_pit_tables(acc, SEASON)
        dry = dict(acc.con.sql("SELECT session_key, dry FROM race_eligibility").fetchall())
        loss = stop_losses(stops, laps, pcfg)
        lowest = _lowest_stop(acc, stops, laps, loss, pcfg)
    finally:
        acc.close()
    rows, not_scored = [], []
    for sk in races:
        own = loss[(stops["session_key"].astype(int) == sk) & np.isfinite(loss)]
        e = est[sk]
        if not dry.get(sk):
            not_scored.append({"session_key": sk, "reason": "not a dry race"})
            continue
        if own.size < min_stops:
            not_scored.append({"session_key": sk, "reason": f"{own.size} usable own stops"})
            continue
        own_median = float(np.median(own))
        rows.append({
            "session_key": sk, "circuit_key": circuit[sk], "path": e["level"],
            "earlier_stops_used": e["stops_used"], "estimate": e["value"],
            "own_stops": int(own.size), "own_median": own_median,
            "error": e["value"] - own_median, "naive": e["naive"],
            "naive_error": e["naive"] - own_median,
            "few_circuit_stops": e["level"] == "circuit" and e["stops_used"] < min_stops,
        })  # fmt: skip
    summary = {}
    for name, sel in (
        ("circuit", [r for r in rows if r["path"] == "circuit"]),
        ("circuit_fewer_than_min_earlier_stops", [r for r in rows if r["few_circuit_stops"]]),
        ("circuit_at_least_min_earlier_stops",
         [r for r in rows if r["path"] == "circuit" and not r["few_circuit_stops"]]),
        ("global", [r for r in rows if r["path"] == "global"]),
        ("all", rows),
    ):  # fmt: skip
        summary[name] = {
            "d14": _error_summary([r["error"] for r in sel]),
            "naive": _error_summary([r["naive_error"] for r in sel]),
        }
    usable = loss[np.isfinite(loss)]
    q = (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1)
    res = {
        "provenance": prov,
        "min_stops_for_error": min_stops,
        "races": rows,
        "not_scored": not_scored,
        "summary": summary,
        "per_stop_loss": {
            "candidate_stops": int(loss.size),
            "usable_stops": int(usable.size),
            "quantiles": {p: float(np.quantile(usable, p)) for p in q},
            "mean": float(usable.mean()),
            "sd": float(usable.std(ddof=1)),
        },  # fmt: skip
        "lowest_stop": lowest,
    }
    _dump("pit_loss_results.json", res)
    allres = _load("results.json")
    allres["pit_loss"] = res
    allres["report_provenance"] = prov
    _dump("results.json", allres)
    _write_report(allres)
    print(f"stage p: {len(rows)} races scored, {len(not_scored)} not scored")


# --- report ---------------------------------------------------------------------------------


def _f(x, nd=3) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def _ci(d, nd=3) -> str:
    return f"{_f(d['estimate'] if 'estimate' in d else d['mean'], nd)} " \
           f"[{_f(d['lower'], nd)}, {_f(d['upper'], nd)}]"  # fmt: skip


def render(res: dict, a: dict, g_fuel: dict | None = None) -> str:
    mc = res["metrics_config"]
    hs = mc["horizons"]
    b, c = res["stage_b"], res["stage_c"]
    L = ["# M5 baselines: first real 2024 run (B0, B1, B2)", ""]
    L += [
        "Generated by `uv run python -m f1_strategy.baseline_run {a,b,c,d}`; numbers in "
        "`reports/m5_baselines/results.json`. Descriptive only: no keep/drop verdict (M6). "
        "Intervals: estimate ± 1.645 × race-cluster bootstrap SD (D19), approximate with "
        f"{b['common_set_races']} races. Errors are forecast minus observed, in seconds.",
        "",
        f"- Model commit: `{a['provenance']['head']}`; stages a–c ran there with a clean "
        "tracked tree (the runner then untracked).",
        f"- This report: runner committed at `{res['report_provenance']['head']}`, tracked "
        f"tree clean: {res['report_provenance']['tracked_tree_clean']}; model, metric and "
        "config code unchanged since the model commit (checked by the runner).",
        "",
        "## a. Forecasts",
        "",
        f"- 2024 races: {a['races']}; eligible origins: {a['origins']}; grid rows: "
        f"{a['grid_rows']}.",
        "- Finite grid rows: "
        + ", ".join(f"{m} {n}" for m, n in a["finite_rows"].items())
        + f". Races without a B2 fit: {a['b2_fit_missing_races'] or 'none'}.",
        f"- Unsupported-compound origins: {a['unsupported_origins']}.",
        f"- B1 capped grid rows (target age beyond the oldest used age): {a['b1_capped_rows']}.",
        "- Per-window B2 fits saved in `b2_fits_2024.json`; `g` is not reported here (S9).",
        "",
        "## b. Common scored set (D17)",
        "",
        "| Item | Count |",
        "|---|---|",
        f"| 2024 origins | {b['origins_2024']} |",
        f"| Eligible origins | {b['eligible_origins_2024']} |",
        f"| … in races that are not dry (outside D11 primary) | "
        f"{b['eligible_origins_in_non_dry_races']} |",
        f"| Population origins (eligible, dry) | {b['population_origins']} |",
        f"| … without any clean target at stint laps ≤ 15 | "
        f"{b['population_origins_without_clean_target']} |",
        f"| Population target laps | {b['population_target_laps']} |",
        f"| Target laps without a grid row | {b['target_laps_without_grid_row']} |",
    ]
    for m in MODELS:
        L.append(f"| Target laps without a {m} forecast | {b['dropped_target_laps_by_model'][m]}"
                 f" ({len(b['dropped_origins_by_model'][m])} origins) |")  # fmt: skip
    L += [
        f"| **Common scored set: target laps** | **{b['common_set_target_laps']}** |",
        f"| Common scored set: origins / races | {b['common_set_origins']} / "
        f"{b['common_set_races']} |",
        "| Laps at stint lap ≤ h | "
        + ", ".join(f"h={h}: {n}" for h, n in b["common_set_laps_at_h"].items())
        + " |",
        "| Coverage (M3) | "
        + ", ".join(f"h={h}: {v:.3f}" for h, v in b["coverage"].items())
        + " |",
        "| Share of population origins reaching h | "
        + ", ".join(f"h={h}: {v:.3f}" for h, v in b["reached"].items())
        + " |",
        "",
    ]
    for m in MODELS:
        if b["dropped_origins_by_model"][m]:
            L.append(f"Origins dropped for {m}: {b['dropped_origins_by_model'][m]}.")
    L += [
        "",
        "## c. Δ_NI re-check (D19), B2 vs B1",
        "",
        "| h | SD of paired MAE difference (s) |",
        "|---|---|",
        *[f"| {h} | {v:.4f} |" for h, v in c["sd"].items()],
        "",
        f"(z₀.₉₅ + z₀.₈₀) × max SD = {c['z']:.3f} × {c['max_sd']:.4f} = "
        f"{c['z'] * c['max_sd']:.4f} s against Δ_NI = {c['margin']} s "
        f"(needs max SD ≤ {c['required_sd_max']:.4f} s): "
        f"**{'adequately powered' if c['powered'] else 'underpowered'}**.",
        "",
        "## d. Metrics on the common scored set",
        "",
        "### Pooled MAE and RMSE (headline)",
        "",
        "| Model | "
        + " | ".join(f"MAE h={h} [90 %]" for h in hs)
        + " | "
        + " | ".join(f"RMSE h={h}" for h in hs)
        + " |",
        "|---|" + "---|" * (2 * len(hs)),
    ]
    for m in MODELS:
        p = res["models"][m]["pooled"]
        L.append(f"| {m} | " + " | ".join(
            f"{p[h]['mae']:.3f} [{p[h]['mae_lower']:.3f}, {p[h]['mae_upper']:.3f}]" for h in hs)
            + " | " + " | ".join(f"{p[h]['rmse']:.3f}" for h in hs) + " |")  # fmt: skip
    L += [
        "",
        "### Origin-weighted MAE (secondary; never enters D9)",
        "",
        "| Model | " + " | ".join(f"h={h}" for h in hs) + " |",
        "|---|" + "---|" * len(hs),
    ]
    for m in MODELS:
        o = res["models"][m]["origin_weighted_mae"]
        L.append(f"| {m} | " + " | ".join(f"{o[h]:.3f}" for h in hs) + " |")
    L += [
        "",
        "### Paired race-cluster differences (MAE of first minus second; 90 % interval)",
        "",
        "| Pair | " + " | ".join(f"h={h}" for h in hs) + " |",
        "|---|" + "---|" * len(hs),
    ]
    for pair, d in res["paired"].items():
        L.append(f"| {pair} | " + " | ".join(_ci(d[h], 4) for h in hs) + " |")
    L += ["", "### MAE by stint lap", "", "| Stint lap | n | " + " | ".join(MODELS) + " |",
          "|---|---|" + "---|" * len(MODELS)]  # fmt: skip
    for j in res["models"]["B0"]["by_stint_lap"]:
        n = res["models"]["B0"]["by_stint_lap"][j]["n"]
        maes = [res["models"][m]["by_stint_lap"][j]["mae"] for m in MODELS]
        L.append(f"| {j} | {n} | " + " | ".join(f"{v:.3f}" for v in maes) + " |")
    L += ["", "### Mean signed error by stint lap (forecast minus observed)", "",
          "| Stint lap | " + " | ".join(MODELS) + " |", "|---|" + "---|" * len(MODELS)]  # fmt: skip
    for j in res["signed_by_stint_lap"]["B0"]:
        vals = [res["signed_by_stint_lap"][m][j] for m in MODELS]
        L.append(f"| {j} | " + " | ".join(f"{v:+.3f}" for v in vals) + " |")
    r2 = res["b2_signed_by_race"]
    q = r2["quantiles"]
    L += [
        "",
        "### Per-race mean signed B2 error",
        "",
        f"Mean over each race's target laps in the common set (stint laps ≤ 15), "
        f"{r2['races']} races.",
        "",
        "| min | 10 % | 25 % | median | 75 % | 90 % | max | mean | SD | races < 0 |",
        "|---|---|---|---|---|---|---|---|---|---|",
        "| "
        + " | ".join(f"{v:+.3f}" for v in q.values())  # stored in quantile order
        + f" | {r2['mean_of_race_means']:+.3f} | {r2['sd_of_race_means']:.3f} | "
        f"{r2['races_negative']} |",
        "",
        "| Race | " + " | ".join(str(r) for r in r2["per_race"]) + " |",
        "|---|" + "---|" * len(r2["per_race"]),
        "| B2 | " + " | ".join(f"{v:+.3f}" for v in r2["per_race"].values()) + " |",
    ]
    L += [
        "",
        "### Post-stop level error and degradation-slope error (per origin)",
        "",
        "Post-stop: predicted minus observed mean of the first 3 clean targets at stint laps "
        "≤ 6 (at least 2). Slope: predicted minus observed net OLS slope over stint lap "
        "(s/lap; at least 5 targets spanning 5 laps). Mean with 90 % race-cluster interval.",
        "",
        "| Model | Post-stop n | mean [90 %] | median | mean abs | Slope n | mean [90 %] "
        "| median | mean abs |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m in MODELS:
        p, g = res["models"][m]["post_stop"], res["models"][m]["degradation_slope"]
        L.append(f"| {m} | {p['n']} | {_ci(p)} | {p['median']:.3f} | {p['mae']:.3f} | "
                 f"{g['n']} | {_ci(g, 4)} | {g['median']:.4f} | {g['mae']:.4f} |")  # fmt: skip
    L += [
        "",
        "### Censoring diagnostic (H8, descriptive)",
        "",
        "Lap-pooled MAE of origins that reached h and those that did not, by stint end type, "
        f"at stint laps ≤ h and in the common window ≤ {mc['censoring_window']}.",
        "",
    ]
    for h in hs:
        L += [f"**h = {h}**", "",
              "| End type | Reached | Origins | " + " | ".join(
                  f"{m} ≤h | {m} ≤{mc['censoring_window']}" for m in MODELS) + " |",
              "|---|---|---|" + "---|---|" * len(MODELS)]  # fmt: skip
        rows0 = res["models"]["B0"]["censoring"][h]
        for i, r0 in enumerate(rows0):
            L.append(f"| {r0['end_type']} | {'yes' if r0['reached'] else 'no'} | "
                     f"{r0['origins']} | " + " | ".join(
                         f"{_f(res['models'][m]['censoring'][h][i]['mae_h'])} | "
                         f"{_f(res['models'][m]['censoring'][h][i]['mae_window'])}"
                         for m in MODELS) + " |")  # fmt: skip
        L.append("")
    L += ["### Pooled MAE by stint end type", ""]
    L += _group_table(res["by_end_type"], hs)
    L += [
        "",
        "### Separate rows",
        "",
        "Pooled MAE on the common scored set restricted to the row's origins (or laps, for "
        "B1's capped laps: target age beyond B1's oldest used age on that C-code; descriptive "
        "only, D15).",
        "",
    ]
    L += _group_table(res["rows"], hs)
    L += ["", f"Unsupported-compound origins in the common set: "
          f"{[tuple(o) for o in res['unsupported_origins']]}.",
          ""]  # fmt: skip
    if "b2_race" in res:
        L += _render_b2race(res, hs, mc)
    if g_fuel is not None:
        L += _render_g(g_fuel)
    if "pit_loss" in res:
        L += _render_pit_loss(res["pit_loss"])
    return "\n".join(L) + "\n"


def _render_g(g: dict) -> list[str]:
    fr, sm = g["fuel_reference"], g["summary"]
    n2 = g["context_N2_per_race_median_first_lap_6"]
    L = [
        "## S9. Common trend `g` per training window against the fuel reference",
        "",
        "Descriptive only; no action follows from it (pre-registered). `g` (s/lap, positive = "
        "faster each lap) of the B2 history fit at the start of each 2024 race, from the fits "
        "saved in stage a (no refit). Fuel reference: per-circuit fuel gain of the 2019 TUM "
        f"parameter sets, {fr['min']}–{fr['max']} s/lap, median {fr['median']} "
        "(`docs/common_trend.md`); a plausibility reference for the fuel component, not a "
        "validation criterion for `g`, which also contains track evolution. Windows are in "
        "season order; each dry race adds one race to the history, and windows with equal "
        "history share the same fit.",
        "",
        f"- Windows: {sm['windows']}; inside the fuel range: {sm['in_fuel_range']}.",
        f"- `g`: min {sm['min']:.4f}, median {sm['median']:.4f}, max {sm['max']:.4f}; first "
        f"window {sm['first']:.4f}, last {sm['last']:.4f} (change {sm['last_minus_first']:+.4f}).",
        f"- Change per added race: median |Δg| {sm['median_abs_step']:.4f}, max |Δg| "
        f"{sm['max_abs_step']:.4f}; mean |Δg| {sm['abs_step_first_half']:.4f} over the first "
        f"half of the steps and {sm['abs_step_second_half']:.4f} over the second.",
        f"- Context (in-sample, one fit per race, `N2:g_median_by_first_training_lap`, first "
        f"training lap 6): median per-race `g` {n2['2023']:.4f} (2023), {n2['2024']:.4f} "
        "(2024).",
        "- The N2 per-race `g` is not comparable with the pooled B2 `g`: N2 fits `g` per race "
        "with that race's own degradation, B2 pools the history with degradation shared by "
        "C-code. The pooled `g` does not drift up as 2024 races enter the history.",
        "",
        "| Window (race) | Training races | g | Δg | g − fuel median | In fuel range |",
        "|---|---|---|---|---|---|",
    ]
    for w in g["windows"]:
        step = "—" if w["step"] is None else f"{w['step']:+.4f}"
        inside = "yes" if w["in_fuel_range"] else "no"
        L.append(f"| {w['session_key']} | {w['training_races']} | {w['g']:.4f} | {step} | "
                 f"{w['minus_fuel_median']:+.4f} | {inside} |")  # fmt: skip
    return [*L, ""]


def _render_b2race(res: dict, hs, mc) -> list[str]:
    r = res["b2_race"]
    models = (*MODELS, B2RACE)
    per = {**res["models"], B2RACE: r["metrics"]}
    signed = {**res["signed_by_stint_lap"], B2RACE: r["signed_by_stint_lap"]}
    c = r["common_set"]
    L = [
        "## S8. B2 + race: first real 2024 run",
        "",
        "B2 with δ contrasts, d and `g` updated by the current race's laps known at t0 (D12, "
        "D18 and its implementation note). Descriptive only: no keep/drop verdict (M6). B0, B1 "
        "and B2 are the S7 forecasts, unchanged; their rows are repeated for reference.",
        "",
        f"- Model state: `{r['stage_r_provenance']['head']}`; forecasts (stage r) and scores "
        f"(stage s) on `{r['provenance']['head']}`, tracked tree clean: "
        f"{r['provenance']['tracked_tree_clean']}; B0–B2, metric and config code unchanged "
        "since the S7 model commit apart from the B2 + race additions (checked by the runner).",
        f"- Common scored set: {c['s7_target_laps']} target laps, {c['s7_origins']} origins; "
        f"rows without a B2 + race forecast: {c['rows_without_finite_b2race']}; unchanged from "
        f"S7: {c['unchanged']}. Where no parameter updated, B2 + race equals B2 on every row: "
        f"{r['no_update_equals_b2']}.",
        "",
        "### Pooled MAE and RMSE",
        "",
        "| Model | "
        + " | ".join(f"MAE h={h} [90 %]" for h in hs)
        + " | "
        + " | ".join(f"RMSE h={h}" for h in hs)
        + " |",
        "|---|" + "---|" * (2 * len(hs)),
    ]
    for m in models:
        p = per[m]["pooled"]
        L.append(f"| {m} | " + " | ".join(
            f"{p[h]['mae']:.3f} [{p[h]['mae_lower']:.3f}, {p[h]['mae_upper']:.3f}]" for h in hs)
            + " | " + " | ".join(f"{p[h]['rmse']:.3f}" for h in hs) + " |")  # fmt: skip
    L += [
        "",
        "### Origin-weighted MAE (secondary)",
        "",
        "| Model | " + " | ".join(f"h={h}" for h in hs) + " |",
        "|---|" + "---|" * len(hs),
    ]
    for m in models:
        o = per[m]["origin_weighted_mae"]
        L.append(f"| {m} | " + " | ".join(f"{o[h]:.3f}" for h in hs) + " |")
    L += [
        "",
        "### Paired race-cluster differences (MAE of B2 + race minus the other; 90 %)",
        "",
        "| Pair | " + " | ".join(f"h={h}" for h in hs) + " |",
        "|---|" + "---|" * len(hs),
    ]
    for pair, d in r["paired"].items():
        L.append(f"| {pair} | " + " | ".join(_ci(d[h], 4) for h in hs) + " |")
    L += ["", "### MAE and mean signed error by stint lap", "",
          "| Stint lap | n | " + " | ".join(f"{m} MAE" for m in models) + " | "
          + " | ".join(f"{m} signed" for m in models) + " |",
          "|---|---|" + "---|" * (2 * len(models))]  # fmt: skip
    for j in per[B2RACE]["by_stint_lap"]:
        n = per[B2RACE]["by_stint_lap"][j]["n"]
        maes = [per[m]["by_stint_lap"][j]["mae"] for m in models]
        sg = [signed[m][j] for m in models]
        L.append(f"| {j} | {n} | " + " | ".join(f"{v:.3f}" for v in maes) + " | "
                 + " | ".join(f"{v:+.3f}" for v in sg) + " |")  # fmt: skip
    L += ["", "### Post-stop level error and degradation-slope error (per origin)", "",
          "| Model | Post-stop n | mean [90 %] | median | mean abs | Slope n | mean [90 %] "
          "| median | mean abs |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for m in models:
        p, g = per[m]["post_stop"], per[m]["degradation_slope"]
        L.append(f"| {m} | {p['n']} | {_ci(p)} | {p['median']:.3f} | {p['mae']:.3f} | "
                 f"{g['n']} | {_ci(g, 4)} | {g['median']:.4f} | {g['mae']:.4f} |")  # fmt: skip
    rb = r["signed_by_race"]
    q = rb["quantiles"]
    L += [
        "", "### Per-race mean signed B2 + race error", "",
        f"{rb['races']} races.", "",
        "| min | 10 % | 25 % | median | 75 % | 90 % | max | mean | SD | races < 0 |",
        "|---|---|---|---|---|---|---|---|---|---|",
        "| " + " | ".join(f"{v:+.3f}" for v in q.values())
        + f" | {rb['mean_of_race_means']:+.3f} | {rb['sd_of_race_means']:.3f} | "
        f"{rb['races_negative']} |",
        "",
        "| Race | " + " | ".join(str(k) for k in rb["per_race"]) + " |",
        "|---|" + "---|" * len(rb["per_race"]),
        "| B2 + race | " + " | ".join(f"{v:+.3f}" for v in rb["per_race"].values()) + " |",
        "",
        "### Censoring diagnostic (H8, descriptive), B2 + race",
        "",
    ]  # fmt: skip
    for h in hs:
        L += [f"**h = {h}**", "", "| End type | Reached | Origins | ≤h | "
              f"≤{mc['censoring_window']} |", "|---|---|---|---|---|"]  # fmt: skip
        for row in per[B2RACE]["censoring"][h]:
            reached = "yes" if row["reached"] else "no"
            L.append(f"| {row['end_type']} | {reached} | {row['origins']} | "
                     f"{_f(row['mae_h'])} | {_f(row['mae_window'])} |")  # fmt: skip
        L.append("")
    L += ["### Pooled MAE by stint end type", ""]
    L += _group_table(r["by_end_type"], hs, models)
    L += ["", "### Separate rows", ""]
    L += _group_table(r["rows"], hs, models)
    L += [
        "",
        "### Rows split by update and by origin start lap",
        "",
        "`any_update`: origins where at least one parameter updated; `no_update`: none "
        "(B2 + race equals B2 there). Start-lap bands by the origin's first stint lap.",
        "",
    ]
    L += _group_table(r["split_rows"], hs, models)
    for title, u in (("all eligible 2024 origins", r["updates_all_eligible"]),
                     ("origins in the common scored set", r["updates_scored"])):  # fmt: skip
        L += ["", f"### Update summary: {title}", "",
              f"Origins: {u['origins']}; with any update: {u['origins_any_update']}; without "
              f"current-race laps at race lap ≥ 6: {u['origins_without_current_race_laps']}.",
              "", "| Parameter | Parameters | Updated | Origins with update | Blocking reasons |",
              "|---|---|---|---|---|"]  # fmt: skip
        for kind in KINDS:
            k = u[kind]
            reasons = ", ".join(f"{a} {b}" for a, b in k["reasons"].items() if a != "updated")
            L.append(f"| {kind} | {k['parameters']} | {k['updated']} | "
                     f"{k['origins_with_update']} | {reasons} |")  # fmt: skip
        L += ["", "| Start lap | Origins | Any update | δ | d | g |", "|---|---|---|---|---|---|"]
        for band, b in u["by_start_band"].items():
            if b:
                L.append(f"| {band} | {b['origins']} | {b['any']} | {b['delta']} | {b['d']} | "
                         f"{b['g']} |")  # fmt: skip
    L += [
        "",
        "Fits by role and outcome (`rank_deficient`: fitted on the reduced "
        "parameterisation): " + ", ".join(f"{k} {v}" for k, v in r["fits"].items()) + ".",
        "",
    ]
    return L


def _render_pit_loss(p: dict) -> list[str]:
    k = p["min_stops_for_error"]
    L = [
        "## S10. Green-flag pit loss (D14)",
        "",
        "Descriptive only; no verdict. Estimate for a race: the median loss of usable stops at "
        "the same circuit in earlier dry races, otherwise the median of all earlier usable "
        "stops (*global*, flagged unsupported). Naive: the global median for every race "
        "(D14 implementation note). Error = estimate − median of the race's own usable stops "
        f"(final lap classification), for 2024 races with at least {k} usable own stops. "
        "Seconds.",
        "",
        f"- Commit: `{p['provenance']['head']}`, tracked tree clean: "
        f"{p['provenance']['tracked_tree_clean']}.",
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
          "", "Not scored: " + "; ".join(f"{x['session_key']} ({x['reason']})"
                                         for x in p["not_scored"]) + ".", "",
          "### Error summary", "",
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
    q = list(s["quantiles"].values())
    L += ["", "### Per-stop loss (usable stops of 2024 dry races, final classification)", "",
          f"{s['usable_stops']} usable of {s['candidate_stops']} candidate stops; mean "
          f"{s['mean']:.2f}, SD {s['sd']:.2f}.", "",
          "| min | 10 % | 25 % | median | 75 % | 90 % | max |", "|---|---|---|---|---|---|---|",
          "| " + " | ".join(f"{v:.2f}" for v in q) + " |", ""]  # fmt: skip
    lo = p["lowest_stop"]
    i, o = lo["in_lap"], lo["out_lap"]
    refs = ", ".join(f"lap {n} {t:.1f} s (field median {f:.1f} s)" for n, t, f in
                     zip(i["reference_laps"], i["reference_times"], i["field_medians"],
                         strict=True))  # fmt: skip
    L += [f"Lowest per-stop loss: {lo['loss']:.2f} s, race {lo['session_key']}, driver "
          f"{lo['driver_number']}, in-lap {i['pit_lap']} / out-lap {o['pit_lap']}. In-lap side "
          f"{i['contribution']:+.1f} s against reference {refs}; out-lap side "
          f"{o['contribution']:+.1f} s. Lap {lo['lap_before_window']}, before the in-lap "
          f"window, is classified `{lo['lap_before_window_reason']}`. Descriptive; D14 is "
          "unchanged.", ""]  # fmt: skip
    return L


def _group_table(groups: dict, hs, models=MODELS) -> list[str]:
    L = ["| Row | Origins | Laps | " + " | ".join(f"{m} h={h}" for m in models for h in hs)
         + " |", "|---|---|---|" + "---|" * (len(models) * len(hs))]  # fmt: skip
    for g, r in groups.items():
        L.append(f"| {g} | {r['origins']} | {r['laps']} | " + " | ".join(
            _f(r[m][h]["mae"]) for m in models for h in hs) + " |")  # fmt: skip
    return L


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="baseline_run")
    p.add_argument("stage", choices=["a", "b", "c", "d", "g", "r", "s", "p"])
    stage = p.parse_args(argv).stage
    stages = {"a": stage_a, "b": stage_b, "c": stage_c, "d": stage_d, "g": stage_g,
              "r": stage_r, "s": stage_s, "p": stage_p}  # fmt: skip
    stages[stage]()


if __name__ == "__main__":
    main(sys.argv[1:])
