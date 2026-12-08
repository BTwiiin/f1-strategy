"""Synthetic check of the GBM (docs/modelling_plan.md, D31 and its implementation notes; config
``[gbm_check]``; the team size is passed in by the stage, a D21-recorded override). E1 design:
races before ``history_races`` are history only, the rest are forecast walk-forward and scored.

(a) generator without team signal, GBM on the base features: GBM / B2 MAE at each horizon.
(b) team signal, GBM on the base features plus F3a: share of the reachable oracle's gain,
(B2 - GBM) / (B2 - oracle_R), at each horizon; the share of oracle_A's gain is recorded.

- oracle_R: B2 + the cell mean of (noise-free lap time - B2 forecast) by team x C-code x
  target tyre age over the aligned target laps of the seed's scored races.
- oracle_A: B2 fitted (and mu at t0 computed) on the data without the team effect, plus the true
  effect at the target lap.
- F3a (synthetic only): as of each race start, the empirical-Bayes team x C-code slope
  deviation from the window's B2 sample (D35's halves, cell rule and joint fit).
"""

import time
from dataclasses import dataclass, replace

import numpy as np

from f1_strategy import config
from f1_strategy.forecast import harness, metrics, origins, scoring, support, team
from f1_strategy.forecast.b2 import B2
from f1_strategy.forecast.gbm import GBM, GBMConfig
from f1_strategy.synthetic import adapter
from f1_strategy.synthetic.generator import SyntheticConfig, generate_laps
from f1_strategy.synthetic.teams import TeamConfig, effect, team_of, with_teams

HORIZONS = (5, 10, 15)
MAX_STINT_LAP = 15
MIN_CELLS = 3  # as D35: fewer included cells give no F3a in that window


@dataclass(frozen=True)
class GBMCheckConfig:
    seeds: int
    slow_test_seeds: int
    n_races: int
    history_races: int
    noise_sd: float
    max_mae_ratio_null: float
    n_teams: int
    team_degradation_sd: float
    team_pattern_seed: int
    min_oracle_gain_share: float

    @classmethod
    def from_config(cls) -> GBMCheckConfig:
        return cls(**config.load("model")["gbm_check"])

    def teams(self) -> TeamConfig:
        return TeamConfig(self.n_teams, self.team_degradation_sd, self.team_pattern_seed)


# --- F3a (synthetic) -------------------------------------------------------------------------


class F3a:
    """Per race start, {(team, C-code): F3a} from that race's window; cached per race."""

    names = ("f3a",)

    def __init__(self, data, gen: SyntheticConfig, tc: TeamConfig, cfg: GBMConfig):
        self._history = adapter.history_at(data, cfg.b2.first_training_race_lap)
        self._gen, self._tc, self._cfg = gen, tc, cfg
        self._tables: dict[int, dict] = {}
        self.failures: dict[str, int] = {}

    def table(self, race: int) -> dict[tuple[str, str], float]:
        if race not in self._tables:
            self._tables[race], why = self._estimate(race)
            if why:
                self.failures[why] = self.failures.get(why, 0) + 1
        return self._tables[race]

    def _estimate(self, race: int) -> tuple[dict, str | None]:
        b2c = self._cfg.b2
        hist, _ = support.supported_history(self._history(race), b2c.reference_age, b2c.support)
        h = hist.laps
        if h["session_key"].size == 0:
            return {}, "no_history"
        laps = {
            "race": h["session_key"].astype(int), "driver": h["driver_number"].astype(int),
            "team": np.array([f"T{t}" for t in team_of(h["driver_number"], self._gen, self._tc)]),
            "compound": h["compound_code"].astype(str), "age": h["tyre_age"].astype(int),
            "lap": h["lap_number"].astype(int), "y": h["lap_duration"].astype(float),
        }  # fmt: skip
        laps["group"] = np.array([f"{r}:{d}" for r, d in zip(laps["race"], laps["driver"],
                                                             strict=True)])  # fmt: skip
        first, second = team.split_halves(sorted(set(laps["race"].tolist())))
        halves = [{f: v[np.isin(laps["race"], part)] for f, v in laps.items()}
                  for part in (first, second)]  # fmt: skip
        cells, _ = team.select_cells(team.cell_races(halves[0]), team.cell_races(halves[1]),
                                     b2c.support.min_races_per_age)  # fmt: skip
        if len(cells) < MIN_CELLS:
            return {}, "fewer_than_3_cells"
        try:
            fits = [team.fit_half(p["group"], p["compound"], p["age"], p["lap"], p["y"],
                                  p["team"], cells, b2c.reference_age, b2c.huber_k)
                    for p in (*halves, laps)]  # fmt: skip
        except RuntimeError:
            return {}, "fit_raised"
        if any(f is None for f in fits):
            return {}, "rank_deficient"
        s_a, s_b, s_w = (np.array([f.shifts[c] for c in cells]) for f in fits)
        tau2 = max(team.tau2_unclipped(s_a, s_b), 0.0)
        v = float(np.var(s_a - s_b, ddof=1)) / 4
        weight = tau2 / (tau2 + v) if tau2 + v > 0 else 0.0
        return {c: float(weight * s) for c, s in zip(cells, s_w, strict=True)}, None

    def _values(self, race, driver, compound) -> np.ndarray:
        teams = team_of(driver, self._gen, self._tc)
        return np.array([[self.table(int(r)).get((f"T{t}", str(c)), np.nan)]
                         for r, t, c in zip(race, teams, compound, strict=True)])  # fmt: skip

    def training(self, laps):
        return self._values(laps["session_key"], laps["driver_number"], laps["compound_code"])

    def forecast(self, grid):
        return self._values(grid["session_key"], grid["driver_number"], grid["compound_code"])


# --- one seed --------------------------------------------------------------------------------


class _Fixed:
    """Forecasts from fits supplied per race (the harness passes the race id as history)."""

    def __init__(self, name: str, fits: dict, model):
        self.name, self.uses_history, self._fits, self._model = name, True, fits, model

    def fit(self, race):
        return self._fits[race]

    def predict(self, fitted, grid):
        return self._model.predict(fitted, grid)


def _scored(data, origin_cfg, gen, first):
    table = adapter.origin_table(data, origin_cfg, gen.race_laps)
    keep = np.array([s >= first for s in table["session_key"]])
    return {c: v[keep] for c, v in table.items()}


def _window_record(fits: dict) -> dict:
    gbm = list(fits.values())
    return {
        "fallback": {str(r): f.fallback for r, f in fits.items() if f.fallback},
        "best_iteration": {str(r): f.best_iteration for r, f in fits.items()},
        "fitting_rows": {str(r): f.fitting_rows for r, f in fits.items()},
        "early_stopping_races": {str(r): len(f.early_stopping_races) for r, f in fits.items()},
        "dropped_unsupported": sum(f.dropped_unsupported for f in gbm),
        "dropped_failed_fold": sum(f.dropped_failed_fold for f in gbm),
    }


def variant_teams(chk: GBMCheckConfig, variant: str) -> TeamConfig:
    """(a) "null": the neutral extension (the generator's own output); (b) "team": the signal."""
    if variant not in ("null", "team"):
        raise ValueError(variant)
    return chk.teams() if variant == "team" else replace(chk.teams(), degradation_sd=0.0)


def run_seed(chk: GBMCheckConfig, cfg: GBMConfig, origin_cfg, variant: str, seed: int) -> dict:
    """Absolute errors of every forecast on their common set (scored races, stint laps <= 15)
    with the stint lap, and the GBM's per-window record. ``variant``: "null" or "team"."""
    gen = SyntheticConfig(seed=seed, n_races=chk.n_races, noise_sd=chk.noise_sd)
    tc = variant_teams(chk, variant)
    base = generate_laps(gen)
    data = with_teams(base, gen, tc)
    noms = adapter.nominations(base)
    first = chk.history_races
    features = F3a(data, gen, tc, cfg) if variant == "team" else None
    gbm = GBM(cfg, noms, features)
    hist = adapter.history_at(data, cfg.b2.first_training_race_lap)
    fits = {r: gbm.fit(hist(r)) for r in range(first, chk.n_races)}
    models = [_Fixed("B2", {r: f.b2 for r, f in fits.items()}, gbm.b2), _Fixed("GBM", fits, gbm)]
    grid, out = harness.run(_scored(data, origin_cfg, gen, first), int, models, MAX_STINT_LAP)
    target = adapter.targets(data, MAX_STINT_LAP)
    g, t = scoring.align(grid, target)
    obs = target["lap_duration"][t].astype(float)
    fc = {m: out[m][g] for m in ("B2", "GBM")}
    active = np.zeros(grid["stint_lap"].size, dtype=bool)
    for r, f in fits.items():
        rows = grid["session_key"] == r
        part = {c: v[rows] for c, v in grid.items()}
        active[rows] = gbm.active(f, part, out["B2"][rows])
    record = {"windows": _window_record(fits)}
    if variant == "team":
        fc["oracle_R"] = _oracle_r(gen, tc, fc["B2"], grid, g, target, t)
        fc["oracle_A"] = _oracle_a(chk, cfg, origin_cfg, gen, tc, base, noms, grid, g)
        f_train = features.training(hist(chk.n_races).laps)
        record["f3a"] = {"failures": dict(features.failures),
                         "missing_share_training_laps": float(np.mean(np.isnan(f_train))),
                         "missing_share_target_laps":
                             float(np.mean(np.isnan(features.forecast(grid)[g])))}  # fmt: skip
    keep = metrics.common_set(*fc.values())
    record["gbm_active_share"] = float(np.mean(active[g][keep]))
    return record | {
        "abs_err": {m: np.abs(v[keep] - obs[keep]) for m, v in fc.items()},
        "stint_lap": target["stint_lap"][t][keep].astype(int),
    }


def _oracle_r(gen, tc, b2_fc, grid, g, target, t) -> np.ndarray:
    """B2 + cell mean of the noise-free residual by team x C-code x target tyre age."""
    clean = with_teams(generate_laps(replace(gen, noise_sd=0.0)), gen, tc)
    tgt0 = adapter.targets(clean, MAX_STINT_LAP)
    for c in ("session_key", "driver_number", "stint_number", "stint_lap"):
        if not np.array_equal(tgt0[c], target[c]):
            raise RuntimeError("noise-free targets differ from the noisy ones")
    res = tgt0["lap_duration"][t].astype(float) - b2_fc
    cell = np.array([f"{tm}:{c}:{a}" for tm, c, a in zip(
        team_of(grid["driver_number"][g], gen, tc), grid["compound_code"][g],
        grid["tyre_age"][g].astype(int), strict=True)])  # fmt: skip
    ok = np.isfinite(res)
    _, inv = np.unique(cell[ok], return_inverse=True)
    corr = np.full(res.size, np.nan)
    corr[ok] = (np.bincount(inv, res[ok]) / np.bincount(inv))[inv]
    return b2_fc + corr


def _oracle_a(chk, cfg, origin_cfg, gen, tc, base, noms, grid, g) -> np.ndarray:
    """B2 walk-forward on the data without the team effect, plus the true effect."""
    b2 = B2(cfg.b2, noms)
    hist = adapter.history_at(base, cfg.b2.first_training_race_lap)
    fits = {r: b2.fit(hist(r)) for r in range(chk.history_races, chk.n_races)}
    grid_b, out = harness.run(_scored(base, origin_cfg, gen, chk.history_races), int,
                              [_Fixed("B2", fits, b2)], MAX_STINT_LAP)  # fmt: skip
    for c in ("session_key", "driver_number", "stint_number", "stint_lap"):
        if not np.array_equal(grid_b[c], grid[c]):
            raise RuntimeError("grids of the data with and without teams differ")
    e = effect(grid["driver_number"][g], grid["compound_code"][g], grid["tyre_age"][g], gen, tc)
    return out["B2"][g] + e


# --- summaries -------------------------------------------------------------------------------


def _mae(seeds: list[dict], h: int) -> dict[str, float]:
    lap = np.concatenate([s["stint_lap"] for s in seeds])
    models = seeds[0]["abs_err"]
    return {m: float(np.concatenate([s["abs_err"][m] for s in seeds])[lap <= h].mean())
            for m in models}  # fmt: skip


def summarise_null(chk: GBMCheckConfig, seeds: list[dict]) -> dict:
    mae = {h: _mae(seeds, h) for h in HORIZONS}
    ratio = {h: mae[h]["GBM"] / mae[h]["B2"] for h in HORIZONS}
    ok = {h: ratio[h] <= chk.max_mae_ratio_null for h in HORIZONS}
    return {"mae": mae, "ratio": ratio, "ratio_limit": chk.max_mae_ratio_null, "ratio_ok": ok,
            "passed": all(ok.values())}  # fmt: skip


def summarise_team(chk: GBMCheckConfig, seeds: list[dict]) -> dict:
    mae = {h: _mae(seeds, h) for h in HORIZONS}
    out: dict = {"mae": mae, "share_limit": chk.min_oracle_gain_share}
    for key in ("share_R", "share_A", "gain_R", "gain_A", "gain_GBM", "share_ok"):
        out[key] = {}
    for h in HORIZONS:
        m = mae[h]
        gain = {k: m["B2"] - m[v] for k, v in
                (("R", "oracle_R"), ("A", "oracle_A"), ("GBM", "GBM"))}  # fmt: skip
        out["gain_R"][h], out["gain_A"][h], out["gain_GBM"][h] = gain["R"], gain["A"], gain["GBM"]
        out["share_R"][h] = gain["GBM"] / gain["R"]
        out["share_A"][h] = gain["GBM"] / gain["A"]
        out["share_ok"][h] = out["share_R"][h] >= chk.min_oracle_gain_share
    per_seed = [{h: _mae([s], h) for h in HORIZONS} for s in seeds]
    out["per_seed_gain_R"] = {h: [p[h]["B2"] - p[h]["oracle_R"] for p in per_seed]
                              for h in HORIZONS}  # fmt: skip
    out["per_seed_gain_GBM"] = {h: [p[h]["B2"] - p[h]["GBM"] for p in per_seed]
                                for h in HORIZONS}  # fmt: skip
    out["passed"] = all(out["share_ok"].values())
    return out


def _seed_records(seeds: list[dict]) -> dict:
    return {k: [s[k] for s in seeds] for k in seeds[0] if k not in ("abs_err", "stint_lap")}


def run(chk: GBMCheckConfig, seeds=None) -> dict:
    """Both variants over ``seeds`` (default 0..seeds-1); ``chk`` carries the team size."""
    cfg = GBMConfig.from_config()
    origin_cfg = origins.OriginConfig.from_config()
    seeds = list(range(chk.seeds)) if seeds is None else list(seeds)
    result: dict = {
        "seeds": seeds,
        "team_degradation_sd": chk.team_degradation_sd,
        "realised_pattern_sd": float(np.std(chk.teams().pattern(3), ddof=1)),
    }
    for variant, summarise in (("null", summarise_null), ("team", summarise_team)):
        start = time.perf_counter()
        runs = [run_seed(chk, cfg, origin_cfg, variant, s) for s in seeds]
        result[variant] = summarise(chk, runs) | {
            "per_seed": _seed_records(runs),
            "seconds": time.perf_counter() - start,
        }
    result["passed"] = bool(result["null"]["passed"] and result["team"]["passed"])
    return result


def execute(chk: GBMCheckConfig, seeds, variants=("null", "team")) -> list[dict]:
    """Per-seed runs without any summary (development and the slow test)."""
    cfg = GBMConfig.from_config()
    origin_cfg = origins.OriginConfig.from_config()
    return [run_seed(chk, cfg, origin_cfg, v, s) | {"variant": v} for v in variants for s in seeds]
