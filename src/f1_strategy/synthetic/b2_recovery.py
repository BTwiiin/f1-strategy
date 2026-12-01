"""E1: recovery of B2 on the generator (docs/modelling_plan.md, E1 recovery of B2).

Each seed generates ``n_races`` races. Races before ``history_races`` are history only; the
remaining races are forecast walk-forward and scored. Parameters are compared from the fit
at the start of the first scored race (the shortest history). Forecasts are compared with
an oracle that uses the true delta, d and g with the driver level from the same t0
procedure (and the same scale), so the MAE ratio isolates the cost of estimating the
history parameters. The MAE of the noise-free truth is reported as context.

The generator does not slow race laps 2-5, so the mu fallback (D16) is not exercised here.
"""

import time
from dataclasses import dataclass, replace

import numpy as np

from f1_strategy import config
from f1_strategy.forecast import harness, metrics, origins, scoring
from f1_strategy.forecast.b2 import B2, B2Config, B2Fit
from f1_strategy.synthetic import adapter
from f1_strategy.synthetic.generator import SyntheticConfig, generate_laps

HORIZONS = (5, 10, 15)
MAX_STINT_LAP = 15


@dataclass(frozen=True)
class E1Config:
    seeds: int
    parameter_tolerance_sd: float
    max_mae_ratio: float
    noise_df: float
    noise_ar1: float
    n_races: int
    history_races: int
    noise_sd: float

    @classmethod
    def from_config(cls) -> E1Config:
        return cls(**config.load("model")["e1"])

    def conditions(self) -> dict[str, dict]:
        """Generator overrides per condition; the last is recorded, not asserted."""
        return {
            "gaussian": {},
            "student_t": {"noise_df": self.noise_df},
            "ar1": {"noise_ar1": self.noise_ar1},
            "tyre_management": {"variant": "tyre_management"},
        }


ASSERTED = ("gaussian", "student_t", "ar1")


def true_parameters(cfg: SyntheticConfig, ref: int) -> dict[str, float]:
    """True g, d_c and delta_c - delta_first at age ``ref`` (generator reference age differs)."""
    off, deg = np.asarray(cfg.pace_offset), np.asarray(cfg.degradation)
    level = off + deg * (ref - cfg.reference_age)
    out = {"g": cfg.common_trend_gain}
    out |= {f"d:{c}": float(v) for c, v in zip(cfg.compounds, deg, strict=True)}
    out |= {f"delta:{c}": float(level[i] - level[0]) for i, c in enumerate(cfg.compounds) if i > 0}
    return out


def _flat(fit: B2Fit) -> dict[str, float]:
    out = {"g": fit.g} | {f"d:{c}": v for c, v in fit.d.items()}
    return out | {f"delta:{c}": v for c, v in fit.delta.items() if c != fit.compounds[0]}


class _Fixed:
    """B2 forecasts from a fit supplied per race (the harness passes the race id as its
    history): the walk-forward B2 fits, or the oracle's true parameters."""

    def __init__(self, name: str, fits: dict, b2: B2):
        self.name, self.uses_history, self._fits, self._b2 = name, True, fits, b2

    def fit(self, history):
        return self._fits[history]

    def predict(self, fitted, grid):
        return self._b2.predict(fitted, grid)


class _Truth:
    """Noise-free lap times of the same seed (context only)."""

    name, uses_history = "truth", False

    def __init__(self, data):
        self._t = {
            (int(r), int(d), int(n)): t
            for r, d, n, t in zip(
                data.race_id, data.driver_id, data.lap, data.lap_time, strict=True
            )
        }

    def fit(self, history):
        return None

    def predict(self, fitted, grid):
        keys = zip(grid["session_key"], grid["driver_number"], grid["lap_number"], strict=True)
        return np.array([self._t.get((int(r), int(d), int(n)), np.nan) for r, d, n in keys])


def run_seed(e1: E1Config, b2cfg: B2Config, origin_cfg, overrides: dict, seed: int) -> dict:
    """Parameters at the first scored race and pooled absolute errors per model (scored races)."""
    gen = SyntheticConfig(seed=seed, n_races=e1.n_races, noise_sd=e1.noise_sd, **overrides)
    data = generate_laps(gen)
    noise_free = generate_laps(replace(gen, noise_sd=0.0))
    history_at = adapter.history_at(data, b2cfg.first_training_race_lap)
    b2 = B2(b2cfg, adapter.nominations(data))
    true = true_parameters(gen, b2cfg.reference_age)

    # History per scored race; the B2 fit and the oracle (true parameters, same scale).
    fits, oracle_fits = {}, {}
    for race in range(e1.history_races, e1.n_races):
        fit = b2.fit(history_at(race))
        fits[race] = fit
        oracle_fits[race] = replace(
            fit,
            g=true["g"],
            d={c: true[f"d:{c}"] for c in fit.compounds},
            delta={c: true.get(f"delta:{c}", 0.0) for c in fit.compounds},
        )
    table = adapter.origin_table(data, origin_cfg, gen.race_laps)
    scored = np.array([r >= e1.history_races for r in table["session_key"]])
    table = {c: v[scored] for c, v in table.items()}

    grid, out = harness.run(
        table,
        lambda sk: int(sk),
        [_Fixed("B2", fits, b2), _Fixed("oracle", oracle_fits, b2), _Truth(noise_free)],
        MAX_STINT_LAP,
    )
    target = adapter.targets(data, MAX_STINT_LAP)
    g, t = scoring.align(grid, target)
    obs = target["lap_duration"][t].astype(float)
    pred = {m: v[g] for m, v in out.items()}
    keep = metrics.common_set(*pred.values())
    return {
        "params": _flat(fits[e1.history_races]),
        "true": true,
        "abs_err": {m: np.abs(p[keep] - obs[keep]) for m, p in pred.items()},
        "stint_lap": target["stint_lap"][t][keep].astype(int),
        "iterations": fits[e1.history_races].iterations,
    }


def run(e1: E1Config | None = None, conditions=None) -> dict:
    """E1 over all seeds and conditions: per-parameter summary, MAE ratios and checks."""
    e1 = e1 or E1Config.from_config()
    b2cfg = B2Config.from_config()
    origin_cfg = origins.OriginConfig.from_config()
    result = {}
    for name, overrides in e1.conditions().items():
        if conditions is not None and name not in conditions:
            continue
        start = time.perf_counter()
        seeds = [run_seed(e1, b2cfg, origin_cfg, overrides, s) for s in range(e1.seeds)]
        result[name] = summarise(e1, seeds) | {"seconds": time.perf_counter() - start}
    return result


def summarise(e1: E1Config, seeds: list[dict]) -> dict:
    true = seeds[0]["true"]
    tol = e1.parameter_tolerance_sd
    params = {}
    for p, v in true.items():
        est = np.array([s["params"][p] for s in seeds])
        sd = float(est.std(ddof=1))
        bias = float(est.mean() - v)
        params[p] = {
            "true": v,
            "mean": float(est.mean()),
            "bias": bias,
            "sd": sd,
            "max_dev_sd": float(np.max(np.abs(est - v)) / sd),
            "bias_limit": tol * sd / np.sqrt(len(seeds)),
            "within_sd": bool(np.all(np.abs(est - v) <= tol * sd)),
            "bias_ok": abs(bias) <= tol * sd / np.sqrt(len(seeds)),
        }
    lap = np.concatenate([s["stint_lap"] for s in seeds])
    err = {m: np.concatenate([s["abs_err"][m] for s in seeds]) for m in seeds[0]["abs_err"]}
    mae = {h: {m: float(e[lap <= h].mean()) for m, e in err.items()} for h in HORIZONS}
    per_seed = {
        h: [
            float(s["abs_err"]["B2"][s["stint_lap"] <= h].mean()
                  / s["abs_err"]["oracle"][s["stint_lap"] <= h].mean())
            for s in seeds
        ]
        for h in HORIZONS
    }  # fmt: skip
    ratio = {h: mae[h]["B2"] / mae[h]["oracle"] for h in HORIZONS}
    return {
        "params": params,
        "mae": mae,
        "ratio": ratio,
        "max_seed_ratio": {h: max(v) for h, v in per_seed.items()},
        "ratio_ok": {h: ratio[h] <= e1.max_mae_ratio for h in HORIZONS},
        "targets": int(lap.size),
        "max_iterations": max(s["iterations"] for s in seeds),
        "passed": all(p["within_sd"] and p["bias_ok"] for p in params.values())
        and all(ratio[h] <= e1.max_mae_ratio for h in HORIZONS),
    }
