"""Synthetic check of the GAM (docs/modelling_plan.md, D30 and its implementation notes;
config ``[gam_check]``). E1 design: races before ``history_races`` are history only, the rest
are forecast walk-forward and scored; parameters come from the fit at the start of the first
scored race.

(a) correct variant: GAM / B2 MAE ratio at each horizon; g_GAM and the age effect at every
(C-code, age) under E1's per-seed SD rule and seed-mean bias rule. (b) cliff variant: GAM MAE
below B2's at stint laps <= 15, and a smaller mean age-effect error at ages >= the cliff age
supported in every seed. (c) tyre-management variant and the penalties per window: recorded.
"""

import time
from dataclasses import dataclass

import numpy as np

from f1_strategy import config
from f1_strategy.forecast import harness, metrics, origins, scoring
from f1_strategy.forecast.b2 import B2
from f1_strategy.forecast.gam import GAM, GAMConfig
from f1_strategy.synthetic import adapter
from f1_strategy.synthetic.b2_recovery import _Fixed
from f1_strategy.synthetic.generator import SyntheticConfig, generate_laps, tyre_effect

HORIZONS = (5, 10, 15)
MAX_STINT_LAP = 15
MAX_AGE = 80  # truth table length; above every age the generator reaches


@dataclass(frozen=True)
class GAMCheckConfig:
    seeds: int
    slow_test_seeds: int
    n_races: int
    history_races: int
    noise_sd: float
    parameter_tolerance_sd: float
    max_mae_ratio_correct: float
    cliff_age: int
    cliff_slope: float

    @classmethod
    def from_config(cls) -> GAMCheckConfig:
        return cls(**config.load("model")["gam_check"])

    def variants(self, n_compounds: int = 3) -> dict[str, dict]:
        return {
            "correct": {},
            "cliff": {
                "variant": "cliff",
                "cliff_age": (self.cliff_age,) * n_compounds,
                "cliff_slope": self.cliff_slope,
            },
            "tyre_management": {"variant": "tyre_management"},
        }


def true_age_effect(gen: SyntheticConfig, ref: int) -> dict[str, np.ndarray]:
    """Per C-code, the true per-lap age effect at ages 1..MAX_AGE (index age - 1) relative to
    age ``ref`` (the generator's own reference age differs); tyre management excluded."""
    eff = tyre_effect(gen, MAX_AGE)
    return {c: eff[i] - eff[i, ref - 1] for i, c in enumerate(gen.compounds)}


def run_seed(chk: GAMCheckConfig, cfg: GAMConfig, origin_cfg, overrides: dict, seed: int):
    """Fits of both models per scored race, the parameters at the first scored race and the
    absolute errors on their common set (scored races, stint laps <= 15)."""
    gen = SyntheticConfig(seed=seed, n_races=chk.n_races, noise_sd=chk.noise_sd, **overrides)
    data = generate_laps(gen)
    history_at = adapter.history_at(data, cfg.b2.first_training_race_lap)
    noms = adapter.nominations(data)
    b2, gam = B2(cfg.b2, noms), GAM(cfg, noms)
    fits_b2, fits_gam = {}, {}
    for race in range(chk.history_races, chk.n_races):
        hist = history_at(race)
        fits_b2[race], fits_gam[race] = b2.fit(hist), gam.fit(hist)
    table = adapter.origin_table(data, origin_cfg, gen.race_laps)
    scored = np.array([r >= chk.history_races for r in table["session_key"]])
    table = {c: v[scored] for c, v in table.items()}
    grid, out = harness.run(
        table,
        lambda sk: int(sk),
        [_Fixed("B2", fits_b2, b2), _Fixed("GAM", fits_gam, gam)],
        MAX_STINT_LAP,
    )
    target = adapter.targets(data, MAX_STINT_LAP)
    g, t = scoring.align(grid, target)
    obs = target["lap_duration"][t].astype(float)
    keep = metrics.common_set(out["B2"][g], out["GAM"][g])
    first_b2, first_gam = fits_b2[chk.history_races], fits_gam[chk.history_races]
    ref = cfg.b2.reference_age
    ages = np.arange(1, MAX_AGE + 1, dtype=float)
    return {
        "g": {"GAM": first_gam.g, "B2": first_b2.g, "true": gen.common_trend_gain},
        "age_effect": {
            "GAM": {c: first_gam.age[c](ages) for c in first_gam.compounds},
            "B2": {c: first_b2.d[c] * (ages - ref) for c in first_b2.compounds},
            "true": true_age_effect(gen, ref),
        },
        "a_max": dict(first_gam.a_max),
        "abs_err": {m: np.abs(out[m][g][keep] - obs[keep]) for m in ("B2", "GAM")},
        "stint_lap": target["stint_lap"][t][keep].astype(int),
        "tyre_age": grid["tyre_age"][g][keep].astype(int),
        "lambdas": {r: f.lambdas for r, f in fits_gam.items()},
        "iterations": max(f.iterations for f in fits_gam.values()),
        "gam_missing": sum(f is None for f in fits_gam.values()),
    }


def _rule(est: np.ndarray, true: float, tol: float) -> dict:
    """E1's rule for one parameter over seeds: every seed within ``tol`` seed SDs of the truth
    and the seed-mean bias within ``tol`` SD / sqrt(seeds)."""
    sd = float(est.std(ddof=1))
    bias = float(est.mean() - true)
    return {
        "true": float(true),
        "mean": float(est.mean()),
        "bias": bias,
        "sd": sd,
        "max_dev_sd": float(np.max(np.abs(est - true)) / sd),
        "bias_limit": tol * sd / np.sqrt(est.size),
        "within_sd": bool(np.all(np.abs(est - true) <= tol * sd)),
        "bias_ok": bool(abs(bias) <= tol * sd / np.sqrt(est.size)),
    }


def _mae(seeds: list[dict]) -> dict:
    lap = np.concatenate([s["stint_lap"] for s in seeds])
    err = {m: np.concatenate([s["abs_err"][m] for s in seeds]) for m in ("B2", "GAM")}
    return {h: {m: float(e[lap <= h].mean()) for m, e in err.items()} for h in HORIZONS}


def _common_a_max(seeds: list[dict]) -> dict[str, int]:
    return {c: min(s["a_max"][c] for s in seeds) for c in seeds[0]["a_max"]}


def _lambda_counts(seeds: list[dict], grid) -> dict:
    names = list(next(iter(seeds[0]["lambdas"].values())))
    return {
        n: {str(v): sum(lam[n] == v for s in seeds for lam in s["lambdas"].values()) for v in grid}
        for n in names
    }


def _age_error(seeds: list[dict], model: str, ages: dict[str, range]) -> float:
    errs = [
        abs(s["age_effect"][model][c][a - 1] - s["age_effect"]["true"][c][a - 1])
        for s in seeds
        for c, rng in ages.items()
        for a in rng
    ]
    return float(np.mean(errs)) if errs else float("nan")


def summarise_correct(chk: GAMCheckConfig, seeds: list[dict], ref: int) -> dict:
    """(a): MAE ratio per horizon; g_GAM and every (C-code, age != ref) up to the smallest
    A_max over seeds under E1's rule."""
    tol = chk.parameter_tolerance_sd
    mae = _mae(seeds)
    ratio = {h: mae[h]["GAM"] / mae[h]["B2"] for h in HORIZONS}
    params = {"g": _rule(np.array([s["g"]["GAM"] for s in seeds]), seeds[0]["g"]["true"], tol)}
    for c, top in _common_a_max(seeds).items():
        for a in range(1, top + 1):
            if a == ref:
                continue
            est = np.array([s["age_effect"]["GAM"][c][a - 1] for s in seeds])
            params[f"f:{c}:{a}"] = _rule(est, seeds[0]["age_effect"]["true"][c][a - 1], tol)
    failed = [p for p, v in params.items() if not (v["within_sd"] and v["bias_ok"])]
    worst = {}
    for c in seeds[0]["a_max"]:
        keys = [p for p in params if p.startswith(f"f:{c}:")]
        p = max(keys, key=lambda q: params[q]["max_dev_sd"])
        b = max(keys, key=lambda q: abs(params[q]["bias"]) / params[q]["bias_limit"])
        worst[c] = {
            "max_dev_sd": [p, params[p]["max_dev_sd"]],
            "bias_over_limit": [b, abs(params[b]["bias"]) / params[b]["bias_limit"]],
        }
    ratio_ok = {h: ratio[h] <= chk.max_mae_ratio_correct for h in HORIZONS}
    return {
        "mae": mae,
        "ratio": ratio,
        "ratio_limit": chk.max_mae_ratio_correct,
        "ratio_ok": ratio_ok,
        "params": params,
        "comparisons": len(params),
        "failed_params": failed,
        "worst_age_by_compound": worst,
        "b2_g": _rule(np.array([s["g"]["B2"] for s in seeds]), seeds[0]["g"]["true"], tol),
        "passed": all(ratio_ok.values()) and not failed,
    }


def summarise_cliff(chk: GAMCheckConfig, seeds: list[dict]) -> dict:
    """(b): GAM MAE < B2 MAE at stint laps <= 15; mean |age effect - truth| at every age >=
    the cliff age supported in every seed, GAM < B2 (ages cliff..15 as context)."""
    mae = _mae(seeds)
    top = _common_a_max(seeds)
    supported = {c: range(chk.cliff_age, top[c] + 1) for c in top}
    context = {c: range(chk.cliff_age, MAX_STINT_LAP + 1) for c in top}
    err = {m: _age_error(seeds, m, supported) for m in ("GAM", "B2")}
    ctx = {m: _age_error(seeds, m, context) for m in ("GAM", "B2")}
    lap = np.concatenate([s["stint_lap"] for s in seeds])
    age = np.concatenate([s["tyre_age"] for s in seeds])
    mae_ok = mae[MAX_STINT_LAP]["GAM"] < mae[MAX_STINT_LAP]["B2"]
    age_ok = err["GAM"] < err["B2"]
    return {
        "mae": mae,
        "mae_ok": mae_ok,
        "age_error_supported": err,
        "age_error_supported_ages": {c: [r.start, r.stop - 1] for c, r in supported.items()},
        "age_error_ok": age_ok,
        "age_error_10_15_context": ctx,
        "precondition": {
            "share_scored_laps_at_ages_ge_cliff": float(np.mean(age >= chk.cliff_age)),
            "scored_laps": int(lap.size),
        },
        "passed": bool(mae_ok and age_ok),
    }


def summarise_recorded(seeds: list[dict], ref: int) -> dict:
    """(c): seed-mean bias of g and of the age effect (GAM and B2) against the truth without
    tyre management, and the MAE."""
    top = _common_a_max(seeds)
    bias = {}
    for m in ("GAM", "B2"):
        bias[m] = {
            "g": float(np.mean([s["g"][m] - s["g"]["true"] for s in seeds])),
            "age_effect_mean_abs_bias": float(np.mean([
                abs(np.mean([s["age_effect"][m][c][a - 1] - s["age_effect"]["true"][c][a - 1]
                             for s in seeds]))
                for c in top for a in range(1, top[c] + 1) if a != ref
            ])),
        }  # fmt: skip
    return {"bias": bias, "mae": _mae(seeds)}


def run(chk: GAMCheckConfig | None = None, seeds=None, variants=None) -> dict:
    """Every variant over ``seeds`` (default: 0..seeds-1); per variant the summary, the A_max
    range, the penalties chosen per window and the runtime."""
    chk = chk or GAMCheckConfig.from_config()
    cfg = GAMConfig.from_config()
    origin_cfg = origins.OriginConfig.from_config()
    seeds = list(range(chk.seeds)) if seeds is None else list(seeds)
    ref = cfg.b2.reference_age
    result = {"seeds": seeds}
    for name, overrides in chk.variants().items():
        if variants is not None and name not in variants:
            continue
        start = time.perf_counter()
        runs = [run_seed(chk, cfg, origin_cfg, overrides, s) for s in seeds]
        summary = {
            "correct": lambda r: summarise_correct(chk, r, ref),
            "cliff": lambda r: summarise_cliff(chk, r),
            "tyre_management": lambda r: summarise_recorded(r, ref),
        }[name](runs)
        result[name] = summary | {
            "a_max_at_first_scored_race": {
                c: [min(s["a_max"][c] for s in runs), max(s["a_max"][c] for s in runs)]
                for c in runs[0]["a_max"]
            },
            "lambda_counts": _lambda_counts(runs, cfg.lambda_grid),
            "lambdas_by_seed": {str(s): {str(r): v for r, v in x["lambdas"].items()}
                                for s, x in zip(seeds, runs, strict=True)},
            "max_iterations": max(s["iterations"] for s in runs),
            "gam_missing_fits": sum(s["gam_missing"] for s in runs),
            "seconds": time.perf_counter() - start,
        }  # fmt: skip
    result["passed"] = bool(result.get("correct", {}).get("passed")) and bool(
        result.get("cliff", {}).get("passed")
    )
    return result


def execute(chk: GAMCheckConfig, seeds, variants=None) -> list[dict]:
    """Per-seed runs without any summary (development and the slow test): no check criterion
    is computed."""
    cfg = GAMConfig.from_config()
    origin_cfg = origins.OriginConfig.from_config()
    out = []
    for name, overrides in chk.variants().items():
        if variants is None or name in variants:
            out += [run_seed(chk, cfg, origin_cfg, overrides, s) | {"variant": name}
                    for s in seeds]  # fmt: skip
    return out
