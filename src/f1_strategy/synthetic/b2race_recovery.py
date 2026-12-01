"""Synthetic recovery check of B2 + race (D18, docs/modelling_plan.md), with the approved
criteria of config ``[race_update_check]``.

E1 design (races 1-20 history only, the rest scored, noise as N4) with per-race shifts in
delta, d and g drawn N(0, sd) per race. ``B2Race`` runs with the ``[race_update]`` settings.

- (a) for each quantity kind (delta contrast, d, g), over the origins where it was updated:
  mean |updated - race truth| < mean |history value - race truth|;
- (b) with shifts: B2 + race MAE / B2 MAE <= ``max_mae_ratio_shifted`` (stint laps <= 15);
- (c) without shifts: the same ratio <= ``max_mae_ratio_unshifted``.

Recorded, not asserted: tau^2 at the first scored window against the true between-race
variances, update rates by quantity kind and origin start lap, and the number of fits by
role and outcome (ok, rank_deficient, not_converged).

Run: ``uv run python -m f1_strategy.synthetic.b2race_recovery`` (full seeds).
"""

import json
import sys
import time
from dataclasses import dataclass

import numpy as np

from f1_strategy import config
from f1_strategy.forecast import harness, metrics, origins, scoring
from f1_strategy.forecast.b2 import B2, B2Config
from f1_strategy.forecast.b2race import B2Race, RaceUpdateConfig
from f1_strategy.synthetic import adapter
from f1_strategy.synthetic.generator import SyntheticConfig, generate_laps

MAX_STINT_LAP = 15
HORIZONS = (5, 10, 15)
KINDS = ("delta", "d", "g")
START_BINS = ((1, 15), (16, 30), (31, 45), (46, 10**6))


@dataclass(frozen=True)
class CheckConfig:
    seeds: int
    slow_test_seeds: int
    n_races: int
    history_races: int
    noise_sd: float
    race_offset_sd: float
    race_degradation_sd: float
    race_trend_sd: float
    max_mae_ratio_shifted: float
    max_mae_ratio_unshifted: float

    @classmethod
    def from_config(cls) -> CheckConfig:
        return cls(**config.load("model")["race_update_check"])

    def conditions(self) -> dict[str, dict]:
        shifts = {
            "race_offset_sd": self.race_offset_sd,
            "race_degradation_sd": self.race_degradation_sd,
            "race_trend_sd": self.race_trend_sd,
        }
        return {"shifted": shifts, "unshifted": {}}


def race_truth(gen: SyntheticConfig, data, race: int, ref: int) -> dict:
    """True per-race level at age ``ref`` (pace offset), d and g of one race."""
    off, deg, trend = data.race_shift.get(race, (0.0, 0.0, 0.0))
    d = np.asarray(gen.degradation) + deg
    level = np.asarray(gen.pace_offset) + off + d * (ref - gen.reference_age)
    return {
        "level": dict(zip(gen.compounds, level.tolist(), strict=True)),
        "d": dict(zip(gen.compounds, d.tolist(), strict=True)),
        "g": gen.common_trend_gain + float(trend),
    }


def _true_value(truth: dict, key: str, anchor: str) -> float:
    if key == "g":
        return truth["g"]
    kind, code = key.split(":")
    if kind == "d":
        return truth["d"][code]
    return truth["level"][code] - truth["level"][anchor]


def run_seed(chk: CheckConfig, overrides: dict, seed: int) -> dict:
    b2cfg, ru = B2Config.from_config(), RaceUpdateConfig.from_config()
    ocfg = origins.OriginConfig.from_config()
    gen = SyntheticConfig(seed=seed, n_races=chk.n_races, noise_sd=chk.noise_sd, **overrides)
    data = generate_laps(gen)
    noms = adapter.nominations(data)
    history_at = adapter.history_at(data, b2cfg.first_training_race_lap)
    b2 = B2(b2cfg, noms)
    race = B2Race(adapter.race_laps(data, b2cfg.first_training_race_lap), ru, b2cfg, noms)
    table = adapter.origin_table(data, ocfg, gen.race_laps)
    scored = np.array([r >= chk.history_races for r in table["session_key"]])
    table = {c: v[scored] for c, v in table.items()}
    grid, out = harness.run(table, history_at, [b2, race], MAX_STINT_LAP)
    target = adapter.targets(data, MAX_STINT_LAP)
    g, t = scoring.align(grid, target)
    obs = target["lap_duration"][t].astype(float)
    pred = {m: v[g] for m, v in out.items()}
    keep = metrics.common_set(*pred.values())

    param = {k: {"hist": [], "post": []} for k in KINDS}
    status = {k: {} for k in KINDS}
    by_start = {k: {f"{a}-{b}": [0, 0] for a, b in START_BINS} for k in KINDS}
    for u in race.updates:
        truth = race_truth(gen, data, int(u["session_key"]), b2cfg.reference_age)
        for key, s in u["status"].items():
            kind = key.split(":")[0]
            status[kind][s] = status[kind].get(s, 0) + 1
            for a, b in START_BINS:
                if a <= int(u["lap_start"]) <= b:
                    by_start[kind][f"{a}-{b}"][0] += 1
                    by_start[kind][f"{a}-{b}"][1] += s == "updated"
            if s == "updated":
                v = u["values"][key]
                true = _true_value(truth, key, u["values"]["anchor"])
                param[kind]["hist"].append(abs(v["hist"] - true))
                param[kind]["post"].append(abs(v["post"] - true))

    # tau^2 at the first scored window against the true between-race variances.
    first = race.fit(history_at(chk.history_races))
    codes = gen.compounds
    tau2 = {"g": race._tau2(first.past, "g")[1]}
    tau2 |= {f"d:{c}": race._tau2(first.past, "d", c)[1] for c in codes}
    tau2 |= {f"delta:{c}": race._tau2(first.past, "delta", c, codes[0])[1] for c in codes[1:]}
    age = b2cfg.reference_age - gen.reference_age
    true_tau2 = {"g": gen.race_trend_sd**2}
    true_tau2 |= {f"d:{c}": gen.race_degradation_sd**2 for c in codes}
    true_tau2 |= {
        f"delta:{c}": 2 * (gen.race_offset_sd**2 + age**2 * gen.race_degradation_sd**2)
        for c in codes[1:]
    }
    return {
        "abs_err": {m: np.abs(p[keep] - obs[keep]) for m, p in pred.items()},
        "stint_lap": target["stint_lap"][t][keep].astype(int),
        "param": param,
        "status": status,
        "by_start": by_start,
        "tau2": tau2,
        "true_tau2": true_tau2,
        "fits": {f"{role}:{outcome}": n for (role, outcome), n in race.fit_log.items()},
    }


def summarise(chk: CheckConfig, name: str, seeds: list[dict]) -> dict:
    lap = np.concatenate([s["stint_lap"] for s in seeds])
    err = {m: np.concatenate([s["abs_err"][m] for s in seeds]) for m in ("B2", "B2_race")}
    mae = {h: {m: float(e[lap <= h].mean()) for m, e in err.items()} for h in HORIZONS}
    ratio = {h: mae[h]["B2_race"] / mae[h]["B2"] for h in HORIZONS}
    limit = chk.max_mae_ratio_shifted if name == "shifted" else chk.max_mae_ratio_unshifted
    param = {}
    for k in KINDS:
        hist = np.concatenate([s["param"][k]["hist"] for s in seeds]) if seeds else np.array([])
        post = np.concatenate([s["param"][k]["post"] for s in seeds])
        param[k] = {
            "updated": int(post.size),
            "mean_abs_hist": float(hist.mean()) if hist.size else None,
            "mean_abs_post": float(post.mean()) if post.size else None,
            "closer": bool(post.size) and float(post.mean()) < float(hist.mean()),
        }
    status = {k: {} for k in KINDS}
    by_start = {k: {} for k in KINDS}
    for s in seeds:
        for k in KINDS:
            for st, n in s["status"][k].items():
                status[k][st] = status[k].get(st, 0) + n
            for b, (n, u) in s["by_start"][k].items():
                tot = by_start[k].setdefault(b, [0, 0])
                tot[0] += n
                tot[1] += u
    tau2 = {
        q: {"mean_estimate": float(np.mean([s["tau2"][q] for s in seeds])),
            "true": seeds[0]["true_tau2"][q]}
        for q in seeds[0]["tau2"]
    }  # fmt: skip
    fits: dict[str, int] = {}
    for s in seeds:
        for key, n in s["fits"].items():
            fits[key] = fits.get(key, 0) + n
    out = {
        "seeds": len(seeds),
        "fits": dict(sorted(fits.items())),
        "targets": int(lap.size),
        "mae": mae,
        "ratio": ratio,
        "ratio_limit": limit,
        "ratio_ok": ratio[MAX_STINT_LAP] <= limit,
        "param": param,
        "status": status,
        "update_rate_by_start_lap": {
            k: {b: (u / n if n else None) for b, (n, u) in v.items()} for k, v in by_start.items()
        },
        "tau2_first_window": tau2,
    }
    if name == "shifted":
        out["passed"] = out["ratio_ok"] and all(param[k]["closer"] for k in KINDS)
    else:
        out["passed"] = out["ratio_ok"]
    return out


def run(chk: CheckConfig | None = None, seeds: int | None = None) -> dict:
    chk = chk or CheckConfig.from_config()
    n = seeds or chk.seeds
    result = {}
    for name, overrides in chk.conditions().items():
        start = time.perf_counter()
        per_seed = [run_seed(chk, overrides, s) for s in range(n)]
        result[name] = summarise(chk, name, per_seed) | {"seconds": time.perf_counter() - start}
    return result


if __name__ == "__main__":
    res = run(seeds=int(sys.argv[1]) if len(sys.argv) > 1 else None)
    print(json.dumps(res, indent=2))
