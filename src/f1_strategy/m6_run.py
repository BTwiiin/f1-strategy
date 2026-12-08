"""M6 runner (docs/modelling_plan.md, M6 decisions): ``python -m f1_strategy.m6_run``.

    lock --write | lock --check
    stage NAME [--rerun-after-verdict REASON]

Every stage runs the guard (``m6_locks.check``), refuses a dirty tree and the change log's
history being rewritten, checks the stages it consumes (``m6_provenance``) and handles a rerun
after a recorded check or verdict. Stages read the development database only. Each stage is
added in its own M6 step; the others are stubs.
"""

import argparse
import csv
import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from f1_strategy import config, m6_diagnostics, m6_locks, m6_provenance
from f1_strategy.forecast import metrics, scoring
from f1_strategy.m6_locks import OUT_DIR, REPO, GuardError

M5 = REPO / "reports" / "m5_baselines"
OUT = REPO / OUT_DIR
SEASONS = [2023, 2024]
KEY = ("session_key", "driver_number", "stint_number")


def prepare_stage(repo: Path, spec: m6_locks.LockSpec, stage: str, reason: str | None) -> dict:
    """Everything a stage must pass before it computes anything. Returns the guard state and
    the consumed records' outputs."""
    if not m6_locks.tree_clean(repo):
        raise GuardError("stages need a clean tree (outside reports/m6_models)")
    m6_provenance.check_change_log_append_only(repo)
    lock = m6_locks.load_lock(repo)
    state = m6_locks.check(repo, spec, stage, lock)
    stages = m6_locks.lock_stages(lock)
    upstream = m6_provenance.check_upstream(repo, stage, stages, state)
    m6_provenance.prepare_rerun(repo, stage, stages, reason)
    return {"state": state, "upstream": upstream}


def _not_yet(name: str) -> Callable[[dict], None]:
    def run(ctx: dict) -> None:
        raise NotImplementedError(f"stage {name} is not implemented yet")

    return run


def _access():
    from f1_strategy.data.access import Access

    return Access("dev", REPO / config.load("data")["db_dir"], dev_seasons=SEASONS)


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _key(row: dict) -> tuple[int, int, int]:
    return tuple(int(row[c]) for c in KEY)


def _finish(stage: str, ctx: dict, outputs: dict[str, object]) -> None:
    paths = []
    for name, obj in outputs.items():
        path = OUT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
        paths.append(path)
    m6_provenance.write_record(REPO, stage, ctx["state"], paths, ctx["upstream"])
    print(f"stage {stage}: wrote {', '.join(str(p.relative_to(REPO)) for p in paths)}")


def stage_s2(ctx: dict) -> None:
    """M6-S2 (D29): the B2 + race update summary split dry / non-dry, with the expectations
    stated before the run checked one by one."""
    from f1_strategy.baseline_run import _update_summary
    from f1_strategy.forecast import harness, origins
    from f1_strategy.forecast.information import AsOf

    log = json.loads((M5 / "b2race_updates_2024.json").read_text())["origins"]
    b2race = json.loads((M5 / "results.json").read_text())["b2_race"]
    scored = {_key(r) for r in _read_csv(M5 / "scored_set_2024.csv")}
    acc = _access()
    try:
        dry = dict(acc.con.sql("SELECT session_key, dry FROM race_eligibility").fetchall())
    finally:
        acc.close()
    acc = _access()
    try:
        cfg = origins.OriginConfig.from_config()
        history_at = harness.real_history_at(AsOf(acc), cfg.first_training_race_lap)
        races = sorted({o["key"][0] for o in log})
        hist = {r: np.unique(history_at(r).laps["session_key"]).tolist() for r in races}
    finally:
        acc.close()
    res = m6_diagnostics.nondry_split(log, dry, scored, b2race, hist, _update_summary)
    for name, c in res["checks"].items():
        print(f"[{'PASS' if c['pass'] else 'FAIL'}] {name}: {c['detail']}")
    _finish("s2", ctx, {"s2_nondry.json": res})


def stage_s3(ctx: dict) -> None:
    """M6-S3 (D28): extreme per-origin errors of B0, B1, B2 and B2 + race on the common scored
    set, with the B0 laps and the exclusion reasons of the driver's laps up to the origin."""
    from f1_strategy.forecast import origins, scoring
    from f1_strategy.forecast.information import AsOf

    cfg = config.load("evaluation")["diagnostics"]
    rows = _read_csv(M5 / "scored_set_2024.csv")
    race = {(_key(r), int(r["stint_lap"])): float(r["B2_race"])
            for r in _read_csv(M5 / "b2race_forecasts_2024.csv")}  # fmt: skip
    start = {_key(r): int(r["lap_start"]) for r in _read_csv(M5 / "forecasts_2024.csv")}
    keys = np.array([_key(r) for r in rows])
    lap = np.array([int(r["stint_lap"]) for r in rows])
    obs = np.array([float(r["observed"]) for r in rows])
    fc = {m: np.array([float(r[m]) for r in rows]) for m in ("B0", "B1", "B2")}
    fc["B2_race"] = np.array([race[(_key(r), int(r["stint_lap"]))] for r in rows])
    res = m6_diagnostics.extreme_errors(keys, lap, obs, fc, cfg)
    listed = {tuple(e["key"]) for v in res["models"].values() for e in v}
    listed |= {tuple(e["key"]) for e in res["b2_laps"]}
    first = {}
    for r in rows:
        first.setdefault(_key(r), r)
    acc_s = _access()
    try:
        frame = scoring.origin_frame(acc_s)
        t0 = {tuple(int(frame[c][i]) for c in KEY): frame["t0"][i]
              for i in range(len(frame["t0"]))}  # fmt: skip
        scoring.prepare(acc_s)
        acc = _access()
        try:
            info = AsOf(acc)
            details = {}
            for k in sorted(listed):
                b0 = origins.known_clean_laps(info, k[0], k[1], t0[k])[-origins.B0_LAPS :]
                lo = min((x[0] for x in b0), default=start[k])
                window = acc_s.con.sql(
                    "SELECT lap_number, lap_duration, exclusion_reason FROM laps_final "
                    "WHERE session_key = $s AND driver_number = $d AND lap_number >= $a "
                    "AND lap_number < $b ORDER BY lap_number",
                    params={"s": k[0], "d": k[1], "a": lo, "b": start[k]},
                ).fetchall()
                r = first[k]
                details["/".join(map(str, k))] = {
                    "lap_start": start[k],
                    "targets": int(sum(1 for x in keys if tuple(x) == k)),
                    "end_type": r["end_type"],
                    "mu_fallback": r["mu_fallback"] == "True",
                    "unsupported": r["unsupported"] == "True",
                    "b0_laps": [[x[0], x[3]] for x in b0],
                    "laps_to_origin": [[n, d, reason] for n, d, reason in window],
                }
        finally:
            acc.close()
    finally:
        acc_s.close()
    res["origins"] = details
    for model, top in res["models"].items():
        print(
            f"{model}: "
            + ", ".join(
                f"{'/'.join(map(str, e['key']))} {e['mae']:.2f} (z {e['robust_z']:.1f})"
                for e in top
            )
        )
    print(f"B2 laps with |error| > {cfg['b2_lap_error_threshold_s']} s: {len(res['b2_laps'])}")
    _finish("s3", ctx, {"s3_extremes.json": res})


# --- M6-S5: baseline verdicts (D22-D27) ------------------------------------------------------

B2RACE = "B2_race"
# (complex, simpler); the M5 key is "complex-simpler".
S5_PAIRS = (("B1", "B0"), ("B2", "B1"), ("B2", "B0"), (B2RACE, "B2"))
# Stated before the run: both h = 10 intervals published in M5 contain 0 (M6 decisions).
S5_PREDETERMINED = {"B1-B0", f"{B2RACE}-B2"}
PREDETERMINED = "predetermined by the published M5 interval"
BANDS_LABEL = "descriptive (D42): not a D9 test, not counted in D43"
COMMON_ORIGINS, COMMON_TARGET_LAPS = 598, 7355  # the M5 S7 common scored set
S5_SEASON = 2024


class StageError(RuntimeError):
    pass


def round_map(acc, season: int = S5_SEASON) -> dict[int, int]:
    """Round -> race session key: position in the season's full race calendar by event order
    (the forecast pipeline's schedule; every race, dry or not)."""
    from f1_strategy.forecast import origins
    from f1_strategy.forecast.information import AsOf

    rows = origins._Schedule(AsOf(acc)).row
    return {r["race_index"]: k for k, r in rows.items() if r["season"] == season}


def s5_errors(scored: list[dict], b2race: list[dict]) -> dict[str, np.ndarray]:
    """Absolute errors of every model on the common scored set, plus race and stint lap. D27:
    raises unless every model has a finite forecast for every row and the set is the S7 one."""
    keys = [(*_key(r), int(r["stint_lap"])) for r in scored]
    race_fc = {(*_key(r), int(r["stint_lap"])): float(r[B2RACE]) for r in b2race}
    # D42 start laps: the column M5 used for its start-band split (B2 + race forecasts).
    start = {(*_key(r), int(r["stint_lap"])): int(r["lap_start"]) for r in b2race}
    fc = {m: np.array([float(r[m]) for r in scored]) for m in ("B0", "B1", "B2")}
    fc[B2RACE] = np.array([race_fc.get(k, np.nan) for k in keys])
    origins = {k[:3] for k in keys}
    problems = {m: int((~np.isfinite(v)).sum()) for m, v in fc.items() if not np.isfinite(v).all()}
    if problems or (len(origins), len(keys)) != (COMMON_ORIGINS, COMMON_TARGET_LAPS):
        raise StageError(
            f"D27: rows without a finite forecast {problems}; common set {len(origins)} origins"
            f" / {len(keys)} target laps, expected {COMMON_ORIGINS} / {COMMON_TARGET_LAPS}"
        )
    obs = np.array([float(r["observed"]) for r in scored])
    out = {m: np.abs(v - obs) for m, v in fc.items()}
    out["race"] = np.array([k[0] for k in keys])
    out["stint_lap"] = np.array([k[3] for k in keys])
    out["origin"] = np.array([k[:3] for k in keys])
    out["lap_start"] = np.array([start[k] for k in keys])
    return out


def s5_comparisons(err: dict[str, np.ndarray], round_: np.ndarray, s) -> dict[str, dict]:
    from f1_strategy import m6_verdict

    out = {}
    for a, b in S5_PAIRS:
        fig = m6_verdict.figures(err[a], err[b], err["race"], err["stint_lap"], round_, s)
        out[f"{a}-{b}"] = {"figures": fig, "decision": m6_verdict.decide(fig, s)}
    return out


def start_bands(err: dict[str, np.ndarray], s) -> dict:
    """D42, descriptive: per M5 origin start-lap band, the counts, each model's pooled MAE and
    every S5 paired difference at each horizon, with the main comparison's arguments."""
    from f1_strategy.baseline_run import START_BANDS, _band

    horizons = sorted({s.primary_horizon, *s.noninferiority_horizons})
    models = sorted({m for p in S5_PAIRS for m in p})
    bands = {}
    for lo, hi in START_BANDS:
        m = (err["lap_start"] >= lo) & (err["lap_start"] <= hi)
        sl, race = err["stint_lap"][m], err["race"][m]
        blk = {
            "origins": int(np.unique(err["origin"][m], axis=0).shape[0]) if m.any() else 0,
            "target_laps": int(m.sum()),
            "mae": {x: {} for x in models},
            "paired": {f"{a}-{b}": {} for a, b in S5_PAIRS},
        }
        for h in horizons:
            k = sl <= h
            for x in models:
                blk["mae"][x][h] = metrics.pooled(err[x][m], sl, h)[0] if k.any() else None
            for a, b in S5_PAIRS:
                blk["paired"][f"{a}-{b}"][h] = (
                    metrics.paired_mae_difference(
                        err[a][m][k], err[b][m][k], race[k], s.n_boot, s.seed, s.ci_level
                    )
                    if k.any()
                    else None
                )
        bands[_band(lo)] = blk
    return {"label": BANDS_LABEL, "bands": bands}


def check_reproduction(paired: dict[str, dict], m5: dict[str, dict]) -> None:
    """Every paired estimate, bound and SD equals the M5 value exactly (no tolerance)."""
    bad = [
        f"{pair} h={h} {f}: M6 {v[f]!r} vs M5 {m5[pair][str(h)][f]!r}"
        for pair, by_h in paired.items()
        for h, v in by_h.items()
        for f in ("estimate", "lower", "upper", "sd")
        if v[f] != m5[pair][str(h)][f]
    ]
    if bad:
        raise StageError("paired figures differ from M5:\n" + "\n".join(bad))


def stage_s5(ctx: dict) -> None:
    """M6-S5: the four baseline D9 verdicts from the pinned M5 forecasts, with the locked
    settings only (D26), the D24 ladder status and the D20 note."""
    from f1_strategy import m6_verdict

    s = m6_verdict.VerdictSettings.from_config()
    res5 = json.loads((M5 / "results.json").read_text())
    m5_paired = {**res5["paired"], **res5["b2_race"]["paired"]}
    err = s5_errors(
        _read_csv(M5 / "scored_set_2024.csv"), _read_csv(M5 / "b2race_forecasts_2024.csv")
    )
    acc = _access()
    try:
        rounds = round_map(acc)
    finally:
        acc.close()
    round_of = {k: r for r, k in rounds.items()}
    missing = sorted(set(err["race"].tolist()) - set(round_of))
    if missing:
        raise StageError(f"scored races outside the {S5_SEASON} calendar: {missing}")
    round_ = np.array([round_of[k] for k in err["race"].tolist()])

    comparisons = s5_comparisons(err, round_, s)
    check_reproduction({p: c["figures"]["paired"] for p, c in comparisons.items()}, m5_paired)
    for p in S5_PREDETERMINED:
        d = comparisons[p]["decision"]
        if d["verdict"] != "drop" or "CI_INCLUDES_ZERO" not in d["reasons"]:
            raise StageError(f"{p}: expected drop with CI_INCLUDES_ZERO, got {d}")
        comparisons[p]["predetermined"] = PREDETERMINED

    keep = {p: c["decision"]["verdict"] == "keep" for p, c in comparisons.items()}
    half = {
        k: "first" if s.first_half[0] <= r <= s.first_half[1] else "second"
        for k, r in sorted(round_of.items())
        if k in set(err["race"].tolist())
    }
    res = {
        "settings": {**s.__dict__},
        "rounds": rounds,
        "scored_race_half": half,
        "comparisons": comparisons,
        "ladder": {
            "B1_retained": keep["B1-B0"],
            "B2_retained": keep["B2-B1"] and keep["B2-B0"],
            "b2_race_increment_passed": keep[f"{B2RACE}-B2"],
            "note": "D24: a rung is retained iff it passes D9 against every model below it. "
            "D20: B2 remains the structural base whatever its verdict.",
        },
        "decisive_tests": {"this_stage": len(S5_PAIRS), "d43_maximum": 17},
        "start_bands": start_bands(err, s),  # computed after every verdict; read by none
    }
    for p, c in comparisons.items():
        d = c["decision"]
        print(f"{p}: {d['verdict']} {d['reasons']} gain {d['gain']:+.4f} s"
              f"{' (' + PREDETERMINED + ')' if p in S5_PREDETERMINED else ''}")  # fmt: skip
    _finish("s5", ctx, {"s5_verdicts.json": res})


# --- M6-S6: B2 convergence robustness, byte identity of the S7 outputs -----------------------

# Pinned stage-a outputs that must stay byte-identical; key: M5 file name, value: s6 copy.
S6_FILES = {
    "forecasts_2024.csv": "s6_forecasts_2024.csv",
    "b2_fits_2024.json": "s6_b2_fits_2024.json",
}


def s6_compare(files: dict[str, bytes], lock: dict) -> dict[str, dict]:
    """sha256 of each recomputed stage-a output against its pinned value; raises on a
    mismatch."""
    out = {}
    for name in S6_FILES:
        pinned = lock["artefacts"][f"reports/m5_baselines/{name}"]["sha256"]
        out[name] = {"pinned": pinned, "recomputed": m6_locks.sha256_bytes(files[name])}
    bad = {n: v for n, v in out.items() if v["pinned"] != v["recomputed"]}
    if bad:
        raise StageError(f"S7 outputs not byte-identical to the pinned M5 artefacts: {bad}")
    return out


def stage_s6(ctx: dict) -> None:
    """M6-S6: recompute the S7 forecasts and B2 fits with the current ``forecast/b2.py`` and
    require them byte-identical to the pinned M5 outputs. On a match the record carries the
    old and new ``b2.py`` hashes (the s6 mechanism of ``m6_locks``); otherwise nothing is
    written."""
    from f1_strategy import baseline_run

    lock = m6_locks.load_lock(REPO)
    files = baseline_run.stage_a_files(baseline_run.compute_stage_a())
    hashes = s6_compare(files, lock)
    b2 = {"old": lock["code"][m6_locks.B2_PATH].get("replaces",
                                                    lock["code"][m6_locks.B2_PATH]["sha256"]),
          "new": m6_locks.file_sha256(REPO / m6_locks.B2_PATH)}  # fmt: skip
    paths = []
    for name, copy in S6_FILES.items():
        path = OUT / copy
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[name])
        paths.append(path)
    m6_provenance.write_record(
        REPO, "s6", ctx["state"], paths, ctx["upstream"], extra={"b2": b2, "byte_check": hashes}
    )
    print(f"stage s6: byte-identical {sorted(hashes)}; b2.py {b2['old'][:12]} -> {b2['new'][:12]}")


# --- M6-S7: 2023 B2 forecasts as conformal sources (D37, D38) --------------------------------

S7_SEASON = 2023
S7_ERRORS = "s7_source_errors_2023.csv"
S7_SUMMARY = "s7_sources_2023.json"


def s7_sources(burn_in: dict[int, dict], dry: dict[int, bool], min_history: int) -> dict:
    """Per 2023 race (D38): earlier dry races in its B2 fit, whether the fit exists, whether
    the race is dry, and source = dry, fitted and at least ``min_history`` earlier races."""
    return {
        sk: {**b, "dry": bool(dry[sk]),
             "source": bool(dry[sk]) and b["b2_fit"] and b["history_races"] >= min_history}
        for sk, b in burn_in.items()
    }  # fmt: skip


def s7_errors(
    grid: dict[str, np.ndarray],
    b2: np.ndarray,
    target: dict[str, np.ndarray],
    sources: dict[int, dict],
) -> tuple[list[tuple], dict]:
    """Signed errors (actual - forecast) per origin and stint lap of the eligible origins in
    source races, and counts of the 2023 origins. ``target`` is the scoring side (2023 clean
    target laps); no accuracy summary is formed (D38)."""
    sel = (grid["season"].astype(int) == S7_SEASON) & grid["eligible"].astype(bool)
    rows: dict[tuple, list[int]] = {}
    for k in np.flatnonzero(sel):
        rows.setdefault(tuple(int(grid[c][k]) for c in KEY), []).append(int(k))
    finite = {o: np.isfinite(b2[ks]) for o, ks in rows.items()}
    dry = {o for o in rows if sources[o[0]]["dry"]}
    full = {o for o in dry if finite[o].all()}
    partial = {o for o in dry if finite[o].any() and not finite[o].all()}
    none = dry - full - partial
    src = {o for o in full | partial if sources[o[0]]["source"]}

    gi, ti = scoring.align(grid, target)
    errors, unaligned = [], 0
    with_target = set()
    pos = dict(zip(ti.tolist(), gi.tolist(), strict=True))
    for t in range(len(target["stint_lap"])):
        o = tuple(int(target[c][t]) for c in KEY)
        if o not in src:
            continue
        g = pos.get(t)
        if g is None:
            unaligned += 1
            continue
        if not np.isfinite(b2[g]):
            continue
        with_target.add(o)
        errors.append((*o, int(target["stint_lap"][t]),
                       float(target["lap_duration"][t]) - float(b2[g])))  # fmt: skip
    counts = {
        "eligible_origins": len(rows),
        "eligible_origins_in_non_dry_races": len(rows) - len(dry),
        "eligible_dry_origins": len(dry),
        "with_b2_forecast": len(full),
        "with_partial_b2_forecast": len(partial),
        "without_b2_forecast": {
            "no_b2_fit": sum(not sources[o[0]]["b2_fit"] for o in none),
            "nan_with_b2_fit": sum(sources[o[0]]["b2_fit"] for o in none),
        },
        "with_forecast_in_non_source_races": len((full | partial) - src),
        "source_races": sum(r["source"] for r in sources.values()),
        "source_origins": len(src),
        "source_origins_without_clean_target": len(src - with_target),
        "target_laps_written": len(errors),
        "source_target_laps_without_grid_row": unaligned,
    }
    return errors, counts


def stage_s7(ctx: dict) -> None:
    """M6-S7: B2 walk-forward forecasts of the 2023 eligible dry origins from the M5 S7 compute
    path (whose 2024 outputs must still match the pinned bytes), the D38 source races and the
    signed errors of their origins for S14b. Counts only; no accuracy summary (D38)."""
    from f1_strategy import baseline_run

    lock = m6_locks.load_lock(REPO)
    res = baseline_run.compute_stage_a()
    hashes = s6_compare(baseline_run.stage_a_files(res), lock)
    max_lap = config.load("evaluation")["forecast"]["max_stint_lap"]
    min_history = config.load("evaluation")["conformal"]["min_source_history_races"]
    acc = _access()
    try:
        outcome = scoring.outcomes(acc)
        target = scoring.targets(acc, max_lap)
    finally:
        acc.close()
    dry = {int(sk): bool(d) for sk, d in zip(outcome["session_key"], outcome["dry"], strict=True)}
    sources = s7_sources(res["b2_burn_in"], dry, min_history)
    in_season = target["season"].astype(int) == S7_SEASON
    errors, counts = s7_errors(
        res["grid"], res["out"]["B2"], {c: v[in_season] for c, v in target.items()}, sources
    )
    sizes = [r["history_races"] for r in sources.values() if r["dry"]]
    summary = {
        "season": S7_SEASON,
        "min_source_history_races": min_history,
        "races": {str(sk): r for sk, r in sources.items()},
        "history_size_distribution_dry_races": {str(n): sizes.count(n) for n in sorted(set(sizes))},
        "counts": counts,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    err_path, sum_path = OUT / S7_ERRORS, OUT / S7_SUMMARY
    with err_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([*KEY, "stint_lap", "signed_error"])
        w.writerows([*e[:4], repr(e[4])] for e in errors)
    sum_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    m6_provenance.write_record(
        REPO, "s7", ctx["state"], [err_path, sum_path], ctx["upstream"],
        extra={"stage_a_byte_check": hashes},
    )  # fmt: skip
    print(f"stage s7: {json.dumps(counts, sort_keys=True)}")


# --- M6-S8: synthetic check of the GAM (D30) ------------------------------------------------


def stage_s8(ctx: dict) -> None:
    """M6-S8: the GAM's synthetic check on seeds 0..seeds-1, run once and recorded whatever
    its outcome (D30: a failure is reported and M6 stops)."""
    from f1_strategy.synthetic import gam_check

    res = gam_check.run()
    _finish("s8", ctx, {"s8_gam_check.json": res})
    a, b = res["correct"], res["cliff"]
    print(
        f"stage s8: passed={res['passed']}; (a) ratio_ok={a['ratio_ok']}, "
        f"failed_params={len(a['failed_params'])}/{a['comparisons']}; (b) mae_ok={b['mae_ok']}, "
        f"age_error_ok={b['age_error_ok']}"
    )


# --- M6-S9: record-only, the GAM is not admitted (D47) ---------------------------------------

S9_DECISION = "GAM not admitted (D47)"


def stage_s9(ctx: dict) -> None:
    """M6-S9 under D47: records that the GAM is not admitted, pinned to the failed s8 record.
    No GAM is fitted on any data; refuses if the s8 check passed (D47 would not apply)."""
    record, check = OUT / "s8.json", OUT / "s8_gam_check.json"
    if json.loads(check.read_text())["passed"]:
        raise GuardError("s8 check passed: D47 (GAM not admitted) does not apply")
    res = {
        "decision": S9_DECISION,
        "gam_fitted": False,
        "s8_passed": False,
        "s8_record": {f"{OUT_DIR}/s8.json": m6_locks.file_sha256(record)},
        "s8_check": {f"{OUT_DIR}/s8_gam_check.json": m6_locks.file_sha256(check)},
    }
    _finish("s9", ctx, {"s9_gam_not_admitted.json": res})
    print(f"stage s9: {S9_DECISION}")


# --- M6-S10: the D35 F3 gate on 2023 --------------------------------------------------------

S10_SUMMARY = "s10_f3_gate.json"


def s10_laps(info, cfg) -> tuple[dict[str, np.ndarray], list[int]]:
    """The gate season's D16 training laps (dry races, clean, race lap >= 6), each with its
    team lineage, and the dry races in event order. The cutoff is the first race start of the
    next season, so the history holds every dry race of the gate season."""
    from f1_strategy.forecast import harness, team

    races = info.reference("sessions").filter("session_name = 'Race'")
    rows = sorted(races.project("year, session_key, date_start").fetchall(), key=lambda r: r[2])
    cutoff = min(r[2] for r in rows if r[0] == cfg.season + 1)
    season = [int(r[1]) for r in rows if r[0] == cfg.season]
    first_lap = config.load("model")["b2"]["first_training_race_lap"]
    h = harness.history(info, cutoff, first_lap).laps
    teams = team.race_teams(info, cutoff, team.load_lineage())
    sk, dn = h["session_key"].astype(int), h["driver_number"].astype(int)
    keep = np.isin(sk, season)
    lineage = []
    for s, d in zip(sk[keep], dn[keep], strict=True):
        if (s, d) not in teams:
            raise team.LineageError(f"no race drivers row for session {s}, driver {d}")
        lineage.append(teams[(s, d)])
    laps = {
        "race": sk[keep],
        "driver": dn[keep],
        "stint": h["stint_number"][keep].astype(int),
        "team": np.array(lineage),
        "compound": h["compound_code"][keep].astype(str),
        "age": h["tyre_age"][keep].astype(int),
        "lap": h["lap_number"][keep].astype(int),
        "y": h["lap_duration"][keep].astype(float),
    }
    present = set(laps["race"].tolist())
    return laps, [s for s in season if s in present]


def stage_s10(ctx: dict) -> None:
    """M6-S10: the D35 gate on 2023 (implementation notes under D35). Diagnostic: it decides
    only whether F3 is tested in S13."""
    import time

    from f1_strategy.forecast import team
    from f1_strategy.forecast.information import AsOf

    started = time.perf_counter()
    cfg = team.GateConfig.from_config()
    acc = _access()
    try:
        laps, order = s10_laps(AsOf(acc), cfg)
    finally:
        acc.close()
    res = team.run(laps, order, cfg)
    res |= {
        "season": cfg.season,
        "dry_races": len(order),
        "training_laps": int(laps["y"].size),
        "seconds": time.perf_counter() - started,
    }
    _finish("s10", ctx, {S10_SUMMARY: res})
    print(
        f"stage s10: {res['verdict']}; tau2_team={res['tau2_team']:.3g} "
        f"(unclipped {res['tau2_team_unclipped']:.3g}); q05={res['q']:.3g}; "
        f"zero draws {res['zero_draws']}/{res['samples']}; failed {res['failed_draws']}; "
        f"cells {len(res['cells'])}, dropped {len(res['dropped'])}"
    )


# --- M6-S11: feature columns (D33) -----------------------------------------------------------

S11_FAR = "2100-01-01T00:00:00+00:00"  # retrospective enumeration of the rows only


def s11_rows(info, frame: dict) -> dict[str, list[dict]]:
    """The rows that carry features: every T1 origin of the scoring frame at its t0, and every
    GBM training stint (stints with D16 training laps in a dry race; ``n_rows`` laps) at its
    D31 checkpoint. ``fitted_at`` is when the fitted-set contract adds F1: the stint's
    out-lap start (stint 1: its first lap's start)."""
    from datetime import datetime

    from f1_strategy.forecast import features, harness

    far = datetime.fromisoformat(S11_FAR)
    season = {sk: y for sk, (_, y) in features.circuits(info).items()}
    meeting = dict(
        info.reference("sessions").filter("session_name = 'Race'")
        .project("session_key, meeting_key").fetchall()
    )  # fmt: skip
    origins_ = [
        {"season": int(frame["season"][i]), "session_key": int(frame["session_key"][i]),
         "driver_number": int(frame["driver_number"][i]),
         "stint_number": int(frame["stint_number"][i]), "t": frame["t0"][i],
         "fitted_at": frame["t0"][i], "n_rows": 1}
        for i in range(len(frame["t0"]))
    ]  # fmt: skip
    laps = harness.history(info, far, config.load("model")["b2"]["first_training_race_lap"]).laps
    n: dict[tuple, int] = {}
    code: dict[tuple, str] = {}
    for sk, d, k, c in zip(laps["session_key"], laps["driver_number"], laps["stint_number"],
                           laps["compound_code"], strict=True):  # fmt: skip
        key = (int(sk), int(d), int(k))
        n[key] = n.get(key, 0) + 1
        code.setdefault(key, str(c))
    training, starts = [], {}
    for sk, d, k in sorted(n):
        if sk not in starts:
            starts[sk] = (info.race_start(sk), features.stint_starts(info, sk, far))
        race_start, out_lap = starts[sk]
        s = out_lap.get((d, k))
        training.append({
            "season": season[sk], "session_key": sk, "driver_number": d, "stint_number": k,
            "t": features.training_checkpoint(k, race_start, s), "fitted_at": s,
            "n_rows": n[(sk, d, k)], "training_code": code[(sk, d, k)],
        })  # fmt: skip
    for r in origins_ + training:
        r["meeting_key"] = int(meeting[r["session_key"]])
    return {"origins": origins_, "training": training}


def _s11_frame() -> dict:
    acc_s = _access()
    try:
        return scoring.origin_frame(acc_s)
    finally:
        acc_s.close()


def _missingness(rows: list[dict], columns: Sequence[str]) -> dict:
    """Per season and column: rows, missing rows, missing share; training rows are weighted
    by their laps (``n_rows``)."""
    out: dict = {}
    for season in sorted({r["season"] for r in rows}):
        part = [r for r in rows if r["season"] == season]
        total = sum(r["n_rows"] for r in part)
        cols = {}
        for c in columns:
            miss = sum(r["n_rows"] for r in part if r.get(c) is None)
            cols[c] = {"missing": miss, "share": miss / total if total else None}
        out[str(season)] = {"rows": total, "stints": len(part), "columns": cols}
    return out


def _write_rows(path: Path, rows: list[dict], columns: Sequence[str]) -> None:
    head = ["season", *KEY, "t", "n_rows", *columns]
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows([["" if r.get(c) is None else r[c] for c in head] for r in rows])


def _s11_run(stage: str, ctx: dict, compute: Callable, columns: Sequence[str], extra=None) -> dict:
    import time

    from f1_strategy.forecast.information import AsOf

    started = time.perf_counter()
    frame = _s11_frame()
    acc = _access()
    try:
        info = AsOf(acc)
        rows = s11_rows(info, frame)
        for part in rows.values():
            for r in part:
                r.update(compute(info, r))
    finally:
        acc.close()
    paths = []
    for name, part in rows.items():
        path = OUT / f"{stage}_features_{name}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_rows(path, part, columns)
        paths.append(path)
    summary = {name: _missingness(part, columns) for name, part in rows.items()}
    summary["kinds"] = {
        name: {str(s): _counts([r.get("gap_kind") for r in part if r["season"] == s])
               for s in sorted({r["season"] for r in part})}
        for name, part in rows.items()
    } if "gap_kind" in columns else {}  # fmt: skip
    summary |= extra or {}
    summary["seconds"] = time.perf_counter() - started
    sum_path = OUT / f"{stage}_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n")
    paths.append(sum_path)
    m6_provenance.write_record(REPO, stage, ctx["state"], paths, ctx["upstream"])
    print(f"stage {stage}: wrote {', '.join(str(p.relative_to(REPO)) for p in paths)}")
    return summary


def _counts(values: list) -> dict:
    out: dict = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return out


def stage_s11a(ctx: dict) -> None:
    """M6-S11a: F1, F4, F5 for every origin at t0 and every GBM training stint at its D31
    checkpoint (F1 at the fitted-set contract time). Counts and missingness only."""
    from f1_strategy.forecast import features as ft

    cfg = ft.FeatureConfig.from_config()

    def compute(info, r):
        f1 = (ft.f1(info, r["session_key"], r["driver_number"], r["stint_number"], r["fitted_at"])
              if r["fitted_at"] is not None else dict.fromkeys(ft.F1_COLUMNS))  # fmt: skip
        if r["t"] is None:
            return {**f1, **dict.fromkeys(ft.F4_COLUMNS + ft.F5_COLUMNS)}
        return {**f1, **ft.f4(info, r["session_key"], r["t"], cfg),
                **ft.f5(info, r["session_key"], r["driver_number"], r["t"], cfg)}  # fmt: skip

    _s11_run("s11a", ctx, compute, ft.F1_COLUMNS + ft.F4_COLUMNS + ft.F5_COLUMNS)


def stage_s11b(ctx: dict) -> None:
    """M6-S11b: F6 for every origin at t0 and every training stint at its checkpoint; a
    session contributes only if it ended before the checkpoint."""
    from f1_strategy.forecast import features as ft

    cfg = ft.FeatureConfig.from_config()
    cache: dict = {}

    def compute(info, r):
        if "weekends" not in cache:
            cache["weekends"] = ft.weekends(info)
        wk = cache["weekends"][r["meeting_key"]]
        if r["t"] is None:
            return {**dict.fromkeys(ft.F6_COLUMNS), "ata": (wk.season, wk.name) in ft.ATA_MEETINGS}
        code = r.get("training_code")
        if code is None:
            fit = info.fitted_set(r["session_key"], r["driver_number"], r["stint_number"], r["t"])
            code = None if fit is None else fit["compound_code"]
        return ft.f6(info, wk, r["driver_number"], code, r["t"], cfg)

    _s11_run("s11b", ctx, compute, ft.F6_COLUMNS)


def stage_s11c(ctx: dict) -> None:
    """M6-S11c: F3 is not admitted (gate, D35/s10): nothing computed. F2 is not admitted to the
    GBM (Q8b): the D3 gate per parameter as of each row's race start, counts only."""
    import time

    from f1_strategy.forecast import features as ft
    from f1_strategy.forecast.information import AsOf

    started = time.perf_counter()
    cfg = ft.FeatureConfig.from_config()
    frame = _s11_frame()
    acc = _access()
    try:
        info = AsOf(acc)
        rows = s11_rows(info, frame)
        circuit = ft.circuits(info)
        races = sorted({r["session_key"] for part in rows.values() for r in part},
                       key=info.race_start)  # fmt: skip
        windows = {sk: ft.f2_gate(info, info.race_start(sk), cfg, circuit) for sk in races}
    finally:
        acc.close()
    per_param = {}
    for p in ft.F2_PARAMETERS:
        open_ = [sk for sk in races if windows[sk][p]["open"]]
        per_param[p] = {
            "windows_open": len(open_),
            "windows_with_min_pairs": sum(
                windows[sk][p]["pairs"] >= cfg.min_pooled_edition_pairs for sk in races
            ),  # fmt: skip
            "max_pairs": max(windows[sk][p]["pairs"] for sk in races),
            **{
                f"{name}_rows_open": sum(r["n_rows"] for r in part if r["session_key"] in open_)
                for name, part in rows.items()
            },  # fmt: skip
        }
    res = {
        "f3": "not admitted (gate), D35/s10: nothing computed",
        "f2": "not admitted to the GBM (Q8b): D3 gate counts only",
        "windows": len(races),
        "rows": {name: sum(r["n_rows"] for r in part) for name, part in rows.items()},
        "per_parameter": per_param,
        "by_window": {str(sk): windows[sk] for sk in races},
        "bootstrap": ft.F2_BOOTSTRAP,
        "seed": ft.F2_SEED,
        "seconds": time.perf_counter() - started,
    }
    _finish("s11c", ctx, {"s11c_f2_gate.json": res})
    print(f"stage s11c: F2 windows {len(races)}; " + "; ".join(
        f"{p} open {v['windows_open']} (>= min pairs {v['windows_with_min_pairs']}, "
        f"max pairs {v['max_pairs']})" for p, v in per_param.items()))  # fmt: skip


# --- M6-S12: synthetic check of the GBM (D31) ------------------------------------------------

# D21 override of the locked [gbm_check] team_degradation_sd (0.02): the team-signal size of
# check (b), recorded under D31's implementation notes (smallest grid value with a reachable
# oracle gain of at least 0.028 s at every horizon). The record carries both values.
S12_TEAM_DEGRADATION_SD = 0.04
S12_CODE = ("src/f1_strategy/forecast/gbm.py", "src/f1_strategy/synthetic/gbm_check.py",
            "src/f1_strategy/synthetic/teams.py")  # fmt: skip


def stage_s12(ctx: dict) -> None:
    """M6-S12: the GBM's synthetic check on seeds 0..seeds-1, run once and recorded whatever
    its outcome (D31: a failure is reported and M6 stops)."""
    from dataclasses import replace

    from f1_strategy.synthetic import gbm_check

    locked = gbm_check.GBMCheckConfig.from_config()
    chk = replace(locked, team_degradation_sd=S12_TEAM_DEGRADATION_SD)
    res = gbm_check.run(chk)
    res["team_degradation_sd_override"] = {
        "config": locked.team_degradation_sd, "used": chk.team_degradation_sd,
        "record": "D21 record under D31's implementation notes",
    }  # fmt: skip
    res["b_decisive"] = True
    res["code_sha256"] = {p: m6_locks.file_sha256(REPO / p) for p in S12_CODE}
    _finish("s12", ctx, {"s12_gbm_check.json": res})
    a, b = res["null"], res["team"]
    print(
        f"stage s12: passed={res['passed']}; (a) ratio={a['ratio']}, ok={a['ratio_ok']}; "
        f"(b) share_R={b['share_R']}, ok={b['share_ok']}"
    )


STAGE_RUNNERS: dict[str, Callable[[dict], None]] = {
    name: _not_yet(name) for name in m6_locks.real_spec(REPO).stages
}
STAGE_RUNNERS |= {
    "s2": stage_s2,
    "s3": stage_s3,
    "s5": stage_s5,
    "s6": stage_s6,
    "s7": stage_s7,
    "s8": stage_s8,
    "s9": stage_s9,
    "s10": stage_s10,
    "s11a": stage_s11a,
    "s11b": stage_s11b,
    "s11c": stage_s11c,
    "s12": stage_s12,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="m6_run")
    sub = parser.add_subparsers(dest="cmd", required=True)
    lock = sub.add_parser("lock")
    group = lock.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    run = sub.add_parser("stage")
    run.add_argument("name", choices=sorted(STAGE_RUNNERS))
    run.add_argument("--rerun-after-verdict", metavar="REASON")
    args = parser.parse_args(argv)
    spec = m6_locks.real_spec(REPO)
    if args.cmd == "lock":
        if args.write:
            text = m6_locks.dump_lock(m6_locks.build_lock(REPO, spec))
            (REPO / m6_locks.LOCK_FILE).write_text(text)
            print(f"wrote {m6_locks.LOCK_FILE}")
        else:
            m6_locks.check(REPO, spec, None)
            print("locks hold")
        return
    ctx = prepare_stage(REPO, spec, args.name, args.rerun_after_verdict)
    STAGE_RUNNERS[args.name](ctx)


if __name__ == "__main__":
    main()
