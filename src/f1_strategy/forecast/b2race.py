"""B2 + race: B2 with its parameters updated by the current race's laps known at t0 (D12,
D18 and its implementation note in docs/modelling_plan.md).

At each origin, the B2 form (one intercept per driver, Huber loss, D4) is fitted to every
driver's clean laps of the current race known at t0 at race lap >= 6, read through
``AsOf`` (``real_race_laps``). Quantities: the delta contrasts of each C-code in that fit to
its lowest C-code (the anchor), d_c and g.

Every fit (the current-race fit, each bootstrap draw, each past-race fit and its draws) runs
B2's rank check first. A rank-deficient fit is fitted on a reduced full-rank
parameterisation (a basis of the row space of the within-driver design); only quantities
that are not estimable functions of that design get no estimate from it (decision 4 per
parameter; D18 implementation note). A fit not converged after ``MAX_ITER`` yields no
estimate at all. A quantity is updated only if

1. it is estimable in the current-race fit;
2. at least ``min_drivers`` informative drivers contribute (D18 note);
3. its history value exists;
4. its between-race variance tau^2 comes from at least ``min_tau2_races`` per-race
   estimates in the training window (method of moments, D3; a past race counts only if
   the quantity is estimable in its fit and in all its draws, all converged);
5. tau^2 > 0, and
6. it is estimable in every draw of the current-race bootstrap, all converged.

The updated set U is combined with the history values (B2 in that race, with the prior for
unsupported compounds) as ``theta_hist + S_hist (S_hist + S_race)^-1 (theta_race -
theta_hist)``, ``S_hist = diag(tau^2)``. mu is then re-estimated (D16). With nothing
updated, the forecast equals B2's bit for bit.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import duckdb
import numpy as np

from f1_strategy import config
from f1_strategy.forecast import support
from f1_strategy.forecast.b2 import (
    B2,
    TOL,
    B2Config,
    B2Fit,
    _pace,
    _weighted_within,
    design,
    mu_hat,
    race_parameters,
    robust_sd,
)
from f1_strategy.forecast.harness import History
from f1_strategy.forecast.information import AsOf

RACE_COLUMNS = (
    "driver_number", "stint_number", "lap_number", "compound_code", "tyre_age", "lap_duration",
)  # fmt: skip
# The Huber IRLS with the scale re-estimated every iteration (D4) converges linearly, at
# times very slowly, on small current-race and bootstrap samples (synthetic cases needed
# about 300 and about 1,500 iterations), and a rank-deficient draw was seen to cycle. A fit
# still not converged after MAX_ITER yields no estimate. A fit that converges within B2's
# 100 iterations is unchanged.
MAX_ITER = 10_000
RULES = (
    "not_converged", "not_estimable", "drivers", "no_history_value", "tau2_races",
    "tau2_zero", "bootstrap_not_converged", "bootstrap_not_estimable",
)  # fmt: skip
# Reader of the current race: (session_key, t0, lap_start) -> RACE_COLUMNS arrays of the clean
# laps of every driver known at t0 at race lap >= the first training lap.
RaceLaps = Callable[[Any, Any, int], dict[str, np.ndarray]]


@dataclass(frozen=True)
class RaceUpdateConfig:
    min_drivers: int
    min_tau2_races: int
    bootstrap_samples: int
    bootstrap_seed: int

    @classmethod
    def from_config(cls) -> RaceUpdateConfig:
        ru = config.load("model")["race_update"]
        return cls(
            min_drivers=ru["min_drivers"],
            min_tau2_races=ru["min_tau2_races"],
            bootstrap_samples=ru["bootstrap_samples"],
            bootstrap_seed=ru["bootstrap_seed"],
        )


def real_race_laps(info: AsOf, first_training_race_lap: int) -> RaceLaps:
    """Current-race laps known at t0 (deletions in force at t0), every driver."""

    first_lap = duckdb.ColumnExpression("lap_number") >= duckdb.ConstantExpression(
        int(first_training_race_lap)
    )

    def read(session_key, t0, lap_start) -> dict[str, np.ndarray]:
        rows = (
            info.as_of("laps_clean", t0, int(session_key))
            .filter("exclusion_reason IS NULL")
            .filter(first_lap)
            .project(", ".join(RACE_COLUMNS))
            .order("driver_number, lap_number")
            .fetchall()
        )
        cols = list(zip(*rows, strict=True)) if rows else [()] * len(RACE_COLUMNS)
        return {c: np.array(v, dtype=object) for c, v in zip(RACE_COLUMNS, cols, strict=True)}

    return read


# --- estimation -----------------------------------------------------------------------------


def _codes(compound) -> tuple[str, ...]:
    return tuple(sorted(set(map(str, compound)), key=lambda c: int(c.removeprefix("C"))))


def _centred(x: np.ndarray, idx: np.ndarray, n: int) -> np.ndarray:
    means = (
        np.column_stack([np.bincount(idx, v, n) for v in x.T])
        / np.bincount(idx, minlength=n)[:, None]
    )
    return x - means[idx]


@dataclass(frozen=True)
class Fit:
    """Converged Huber fit of the B2 form on one race. ``proj`` projects onto the row space
    of the within-driver design (the identity at full rank): a quantity v is estimable iff
    proj @ v == v, and its estimate is v @ coef."""

    codes: tuple[str, ...]
    coef: np.ndarray
    proj: np.ndarray

    @property
    def full_rank(self) -> bool:
        return bool(np.allclose(self.proj, np.eye(self.proj.shape[0])))


def huber_fit(group, compound, age, lap, y, ref: int, k: float, codes=None) -> Fit | str:
    """The B2 Huber IRLS (b2.fit_history) after B2's rank check. A rank-deficient design is
    fitted on a reduced full-rank parameterisation, its columns a basis of the row space of
    the within-driver design, so estimable functions are fitted as such. Returns the fit,
    or ``"not_converged"`` (after ``MAX_ITER`` iterations)."""
    codes = codes or _codes(compound)
    x = design(np.asarray(compound, dtype=str), age, lap, codes, ref)
    _, idx = np.unique(group, return_inverse=True)
    n = int(idx.max()) + 1
    xc = _centred(x, idx, n)
    p = x.shape[1]
    rank = np.linalg.matrix_rank(xc)
    if rank == p:
        basis, z = None, x
    else:
        basis = np.linalg.svd(xc, full_matrices=False)[2][:rank].T  # p x rank
        z = x @ basis
    proj = np.eye(p) if basis is None else basis @ basis.T
    if rank == 0:
        return Fit(codes, np.zeros(p), proj)
    w = np.ones(y.size)
    beta, mu = _weighted_within(z, y, w, idx, n)
    for _ in range(MAX_ITER):
        r = y - z @ beta - mu[idx]
        scale = robust_sd(r)
        if scale == 0:
            break
        w = np.minimum(1.0, k * scale / np.maximum(np.abs(r), 1e-300))
        new, mu = _weighted_within(z, y, w, idx, n)
        done = np.max(np.abs(new - beta)) < TOL
        beta = new
        if done:
            break
    else:
        return "not_converged"
    return Fit(codes, beta if basis is None else basis @ beta, proj)


def estimable(fit: Fit, v: np.ndarray) -> bool:
    return bool(np.linalg.norm(fit.proj @ v - v) <= 1e-8 * max(1.0, np.linalg.norm(v)))


def quantity(codes: tuple[str, ...], kind: str, code: str | None = None, anchor=None):
    """Coefficient vector of a quantity in the design of ``codes``; None if a code is absent.
    kind: "delta" (delta_code - delta_anchor), "d" (d_code) or "g"."""
    nc = len(codes)
    v = np.zeros(2 * nc)  # (nc - 1) deltas, nc slopes, g
    if kind == "g":
        v[-1] = 1.0
        return v
    if code not in codes or (kind == "delta" and anchor not in codes):
        return None
    if kind == "d":
        v[nc - 1 + codes.index(code)] = 1.0
        return v
    for c, s in ((code, 1.0), (anchor, -1.0)):
        if codes.index(c) > 0:
            v[codes.index(c) - 1] += s
    return v


def block_bootstrap(laps: Mapping[str, np.ndarray], ref, k, b: int, seed: int) -> list:
    """Driver-block bootstrap: drivers drawn with replacement, each draw a distinct group and
    fitted with the full-sample C-codes (a draw missing one cannot estimate its quantities)."""
    rng = np.random.default_rng(seed)
    drivers = np.unique(laps["driver_number"].astype(int))
    rows = {d: np.flatnonzero(laps["driver_number"].astype(int) == d) for d in drivers}
    codes = _codes(laps["compound_code"])
    fits = []
    for _ in range(b):
        pick = rng.choice(drivers, size=drivers.size, replace=True)
        idx = np.concatenate([rows[d] for d in pick])
        group = np.concatenate([np.full(rows[d].size, i) for i, d in enumerate(pick)])
        fits.append(_fit_laps({c: v[idx] for c, v in laps.items()}, ref, k, group, codes))
    return fits


def _fit_laps(laps, ref, k, group=None, codes=None) -> Fit | str:
    if group is None:
        group = laps["driver_number"].astype(int)
    return huber_fit(
        group, laps["compound_code"].astype(str), laps["tyre_age"].astype(int),
        laps["lap_number"].astype(int), laps["lap_duration"].astype(float), ref, k,
        codes=codes,
    )  # fmt: skip


def tau2_moments(estimates: np.ndarray, sampling_var: np.ndarray) -> float:
    """Method of moments (D3): variance of the per-race estimates minus their mean sampling
    variance, floored at 0."""
    return max(0.0, float(np.var(estimates, ddof=1) - np.mean(sampling_var)))


def combine(theta_hist, tau2, theta_race, cov_race) -> np.ndarray:
    """Precision-weighted mean of the history values (covariance diag(tau2)) and the
    current-race estimates, written without inverting the race covariance."""
    s_h = np.diag(np.asarray(tau2, dtype=float))
    gain = s_h @ np.linalg.inv(s_h + np.atleast_2d(cov_race))
    return np.asarray(theta_hist, float) + gain @ (np.asarray(theta_race, float) - theta_hist)


def informative_drivers(laps: Mapping[str, np.ndarray], kind: str, code=None) -> int:
    """D18 note: delta_c, drivers with laps on c and on another C-code; d_c, drivers with at
    least 2 laps on c at different tyre ages; g, drivers with laps in at least 2 stints."""
    n = 0
    comp = laps["compound_code"].astype(str)
    for d in np.unique(laps["driver_number"].astype(int)):
        m = laps["driver_number"].astype(int) == d
        if kind == "delta":
            n += code in comp[m] and len(set(comp[m])) >= 2
        elif kind == "d":
            n += np.unique(laps["tyre_age"][m & (comp == code)].astype(int)).size >= 2
        else:
            n += np.unique(laps["stint_number"][m].astype(int)).size >= 2
    return int(n)


# --- the model ------------------------------------------------------------------------------


@dataclass(frozen=True)
class PastRace:
    fit: Fit | str
    draws: list  # Fit or "not_converged" per draw

    @property
    def converged(self) -> bool:
        return isinstance(self.fit, Fit) and all(isinstance(d, Fit) for d in self.draws)


@dataclass(frozen=True)
class B2RaceFit:
    base: B2Fit
    past: tuple[PastRace, ...]  # per-race fits of the training window, for tau^2


class B2Race:
    """B2 + race (D12, D18). ``updates`` collects, per origin, the status of every quantity
    (``"updated"`` or the first rule that blocked it, ``RULES``); ``fit_log`` counts every
    fit by role (current, current_draw, past, past_draw) and outcome (ok, rank_deficient:
    fitted on the reduced parameterisation, or not_converged)."""

    name = "B2_race"
    uses_history = True

    def __init__(
        self,
        race_laps: RaceLaps,
        cfg: RaceUpdateConfig | None = None,
        b2_cfg: B2Config | None = None,
        nominations: Mapping[int, Mapping[str, str]] | None = None,
    ):
        self.cfg = cfg or RaceUpdateConfig.from_config()
        self.b2 = B2(b2_cfg, nominations)
        self.race_laps = race_laps
        self.updates: list[dict] = []
        self.fit_log: dict[tuple[str, str], int] = {}
        self._past: dict[tuple, PastRace] = {}

    def _log(self, role: str, fits) -> None:
        for f in fits:
            outcome = f if not isinstance(f, Fit) else "ok" if f.full_rank else "rank_deficient"
            key = (role, outcome)
            self.fit_log[key] = self.fit_log.get(key, 0) + 1

    def fit(self, history: History | None) -> B2RaceFit | None:
        base = self.b2.fit(history)
        if base is None:
            return None
        sample, _ = support.supported_history(
            history, self.b2.cfg.reference_age, self.b2.cfg.support
        )
        h = sample.laps
        past = []
        for sk in dict.fromkeys(h["session_key"].tolist()):
            m = h["session_key"] == sk
            laps = {c: h[c][m] for c in RACE_COLUMNS}
            key = (sk, _codes(laps["compound_code"]))
            if key not in self._past:
                self._past[key] = self._fit_with_draws(laps)
            past.append(self._past[key])
        return B2RaceFit(base, tuple(past))

    def _fit_with_draws(self, laps) -> PastRace:
        ref, k = self.b2.cfg.reference_age, self.b2.cfg.huber_k
        fit = _fit_laps(laps, ref, k)
        draws = block_bootstrap(laps, ref, k, self.cfg.bootstrap_samples, self.cfg.bootstrap_seed)
        self._log("past", [fit])
        self._log("past_draw", draws)
        return PastRace(fit, draws)

    def _tau2(self, past: tuple[PastRace, ...], kind: str, code=None, anchor=None):
        """(number of per-race estimates, tau^2) of a quantity over the training window."""
        est, var = [], []
        for p in past:
            if not p.converged:  # a fit or draw without any estimate: left out
                continue
            v = quantity(p.fit.codes, kind, code, anchor)
            if v is None or not all(estimable(f, v) for f in (p.fit, *p.draws)):
                continue
            est.append(float(v @ p.fit.coef))
            var.append(float(np.var([v @ d.coef for d in p.draws], ddof=1)))
        if len(est) < 2:
            return len(est), 0.0
        return len(est), tau2_moments(np.array(est), np.array(var))

    def updated_parameters(self, fitted: B2RaceFit, used: B2Fit, laps) -> tuple[B2Fit, dict, dict]:
        """Race parameters after the update, the status of every quantity and, per updated
        quantity, its history, current-race and updated values (with the anchor)."""
        if laps["lap_number"].size == 0:
            return used, {}, {}
        ref, k = self.b2.cfg.reference_age, self.b2.cfg.huber_k
        codes = _codes(laps["compound_code"])
        anchor = codes[0]
        cands = [("delta", c) for c in codes[1:]] + [("d", c) for c in codes] + [("g", None)]
        keys = [f"{kind}:{c}" if c else "g" for kind, c in cands]
        point = _fit_laps(laps, ref, k)
        self._log("current", [point])
        if not isinstance(point, Fit):  # not converged: no update, the forecast is B2's
            return used, dict.fromkeys(keys, point), {}
        status, keep = {}, []
        for (kind, c), key in zip(cands, keys, strict=True):
            v = quantity(codes, kind, c, anchor)
            hist_ok = kind == "g" or (c in used.d and (kind == "d" or anchor in used.d))
            if not estimable(point, v):
                status[key] = "not_estimable"
            elif informative_drivers(laps, kind, c) < self.cfg.min_drivers:
                status[key] = "drivers"
            elif not hist_ok:
                status[key] = "no_history_value"
            else:
                n, tau2 = self._tau2(fitted.past, kind, c, anchor)
                if n < self.cfg.min_tau2_races:
                    status[key] = "tau2_races"
                elif tau2 <= 0:
                    status[key] = "tau2_zero"
                else:
                    keep.append((key, kind, c, v, tau2))
        if not keep:
            return used, status, {}
        draws = block_bootstrap(laps, ref, k, self.cfg.bootstrap_samples, self.cfg.bootstrap_seed)
        self._log("current_draw", draws)
        if any(not isinstance(d, Fit) for d in draws):  # a draw without any estimate
            for key, *_ in keep:
                status[key] = "bootstrap_not_converged"
            return used, status, {}
        final = []
        for item in keep:  # decision 4, per parameter
            if all(estimable(d, item[3]) for d in draws):
                final.append(item)
            else:
                status[item[0]] = "bootstrap_not_estimable"
        if not final:
            return used, status, {}

        def hist(kind, c):
            if kind == "g":
                return used.g
            if kind == "d":
                return used.d[c]
            return used.delta[c] - used.delta[anchor]

        theta_h = np.array([hist(kind, c) for _, kind, c, _, _ in final])
        theta_r = np.array([v @ point.coef for _, _, _, v, _ in final])
        boot = np.array(
            [[v @ d.coef for _, _, _, v, _ in final] for d in draws]
        )  # fmt: skip
        cov = np.atleast_2d(np.cov(boot, rowvar=False, ddof=1))
        post = combine(theta_h, [t for *_, t in final], theta_r, cov)
        delta, d, g = dict(used.delta), dict(used.d), used.g
        values = {"anchor": anchor}
        for (key, kind, c, _, _), val, h, r in zip(final, post, theta_h, theta_r, strict=True):
            status[key] = "updated"
            values[key] = {"hist": float(h), "race": float(r), "post": float(val)}
            if kind == "g":
                g = float(val)
            elif kind == "d":
                d[c] = float(val)
            else:
                delta[c] = used.delta[anchor] + float(val)
        return replace(used, delta=delta, d=d, g=g), status, values

    def predict(self, fitted: B2RaceFit | None, grid: Mapping[str, np.ndarray]) -> np.ndarray:
        out = np.full(len(grid["stint_lap"]), np.nan)
        if fitted is None:
            return out
        ref = self.b2.cfg.reference_age
        for sk in dict.fromkeys(grid["session_key"].tolist()):
            sel = np.flatnonzero(grid["session_key"] == sk)
            used = race_parameters(fitted.base, sk, self.b2.nominations)
            rows = grid["origin_row"][sel]
            for i, j in zip(*np.unique(rows, return_index=True), strict=True):
                k = sel[j]
                laps = self.race_laps(sk, grid["t0"][k], int(grid["lap_start"][k]))
                par, status, values = self.updated_parameters(fitted, used, laps)
                self.updates.append({
                    "session_key": sk, "driver_number": grid["driver_number"][k],
                    "stint_number": grid["stint_number"][k], "lap_start": grid["lap_start"][k],
                    "status": status, "values": values,
                })  # fmt: skip
                mu = mu_hat(par, grid["own_laps"][k], bool(grid["mu_fallback"][k]), self.b2.cfg)
                m = sel[rows == i]
                pace = _pace(par, grid["compound_code"][m], grid["tyre_age"][m],
                             grid["lap_number"][m], ref)  # fmt: skip
                out[m] = mu + pace
        return out
