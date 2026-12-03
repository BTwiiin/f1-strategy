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
from collections.abc import Callable
from pathlib import Path

import numpy as np

from f1_strategy import config, m6_diagnostics, m6_locks, m6_provenance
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


STAGE_RUNNERS: dict[str, Callable[[dict], None]] = {
    name: _not_yet(name) for name in m6_locks.real_spec(REPO).stages
}
STAGE_RUNNERS |= {"s2": stage_s2, "s3": stage_s3}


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
