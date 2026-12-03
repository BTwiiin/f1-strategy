"""M6 diagnostics (scoring side; docs/modelling_plan.md, D28 and D29).

- ``nondry_split`` (M6-S2): the B2 + race update summary split by dry and non-dry race, with
  the expectations stated before the run checked one by one.
- ``extreme_errors`` (M6-S3, D28): per model, the origins with the highest per-origin MAE and
  their robust z, plus the B2 target laps above a fixed error. A detector only: nothing is
  excluded and no metric changes.

Locked at the s3 record (``m6_locks``).
"""

from collections.abc import Callable, Iterable, Mapping

import numpy as np

Key = tuple[int, int, int]


# --- M6-S2: non-dry origins in the S8 grid ---------------------------------------------------


def nondry_split(
    log: list[dict],
    dry: Mapping[int, bool],
    scored: set[Key],
    m5: Mapping[str, dict],
    history_sessions: Mapping[int, Iterable[int]],
    summary: Callable[[list[dict]], dict],
) -> dict:
    """``log``: the B2 + race update log (one entry per eligible 2024 origin); ``dry``: race
    dryness; ``scored``: origins of the common scored set; ``m5``: M5's ``updates_all_eligible``
    and ``updates_scored`` blocks; ``history_sessions``: per 2024 race, the races in its B2
    training history (which also holds the races of its tau^2 fits); ``summary``: M5's update
    summary function."""
    key = lambda o: tuple(int(x) for x in o["key"])  # noqa: E731
    is_dry = [bool(dry[o["key"][0]]) for o in log]
    dry_log = [o for o, d in zip(log, is_dry, strict=True) if d]
    nondry_log = [o for o, d in zip(log, is_dry, strict=True) if not d]
    scored_log = [o for o in log if key(o) in scored]
    nondry_races = sorted({o["key"][0] for o in nondry_log})
    in_history = {
        r: sorted(s for s in set(history_sessions[r]) if not dry.get(s, False))
        for r in sorted(history_sessions)
    }
    checks = {
        "scored_block_unchanged": {
            "pass": summary(scored_log) == m5["updates_scored"]
            and summary(log) == m5["updates_all_eligible"],
            "detail": "dry common-set summary equals M5 'scored'; all-eligible equals M5",
        },
        "nondry_only_in_all_eligible": {
            "pass": all(key(o) not in scored for o in nondry_log)
            and all(dry.get(k[0], False) for k in scored)
            and m5["updates_all_eligible"]["origins"] == len(dry_log) + len(nondry_log)
            and m5["updates_scored"]["origins"] == len(scored_log),
            "detail": f"{len(nondry_log)} non-dry origins in races {nondry_races}; none scored",
        },
        "no_nondry_race_in_history": {
            "pass": not any(in_history.values()),
            "detail": f"{len(in_history)} windows checked; non-dry races found: "
            f"{ {r: v for r, v in in_history.items() if v} }; the tau^2 races are a subset "
            "of the B2 history races by the code (forecast/b2race.py:313-323), no M5 output "
            "records them",
        },
    }
    return {
        "checks": checks,
        "origins": {
            "all": len(log),
            "dry": len(dry_log),
            "nondry": len(nondry_log),
            "scored": len(scored_log),
        },  # fmt: skip
        "nondry_races": nondry_races,
        "summary_dry": summary(dry_log),
        "summary_nondry": summary(nondry_log),
        "summary_scored": summary(scored_log),
    }


# --- M6-S3: extreme per-origin errors (D28) --------------------------------------------------


def robust_z(values: np.ndarray, scale: float) -> np.ndarray:
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    return (values - med) / (scale * mad) if mad > 0 else np.full(values.shape, np.nan)


def per_origin_mae(
    keys: np.ndarray, stint_lap: np.ndarray, err: np.ndarray, max_stint_lap: int
) -> dict[Key, tuple[float, int]]:
    """MAE and target count per origin over targets at stint laps <= ``max_stint_lap``."""
    out: dict[Key, list[float]] = {}
    for k, j, e in zip(map(tuple, keys), stint_lap, err, strict=True):
        if j <= max_stint_lap and np.isfinite(e):
            out.setdefault(tuple(int(x) for x in k), []).append(abs(float(e)))
    return {k: (float(np.mean(v)), len(v)) for k, v in out.items()}


def extreme_errors(
    keys: np.ndarray,
    stint_lap: np.ndarray,
    observed: np.ndarray,
    forecasts: Mapping[str, np.ndarray],
    cfg: Mapping[str, float],
) -> dict:
    """Per model: the ``top_k`` origins by MAE with robust z, and every B2 target lap with
    |error| above ``b2_lap_error_threshold_s``. Inputs are read only."""
    out: dict = {"models": {}, "b2_laps": []}
    for model, pred in forecasts.items():
        mae = per_origin_mae(keys, stint_lap, pred - observed, int(cfg["max_stint_lap"]))
        ks = list(mae)
        vals = np.array([mae[k][0] for k in ks])
        z = robust_z(vals, float(cfg["robust_z_scale"]))
        order = np.argsort(-vals, kind="stable")[: int(cfg["top_k"])]
        out["models"][model] = [
            {"key": list(ks[i]), "mae": float(vals[i]), "robust_z": float(z[i]),
             "targets": mae[ks[i]][1]}
            for i in order
        ]  # fmt: skip
    if "B2" in forecasts:
        err = forecasts["B2"] - observed
        for k, j, e in zip(map(tuple, keys), stint_lap, err, strict=True):
            if np.isfinite(e) and abs(e) > float(cfg["b2_lap_error_threshold_s"]):
                out["b2_laps"].append(
                    {"key": [int(x) for x in k], "stint_lap": int(j), "error": float(e)}
                )
    return out
