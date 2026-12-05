"""Structural baseline B2 (docs/scope.md, Pace model; docs/forecasting.md, Model ladder).

``lap_time = mu_ir + delta_c + d_c * (a - ref) - g * l``, with ``ref`` the reference tyre
age (D1) and linear tyre-age effects. ``delta_c``, ``d_c`` and ``g`` come from history only
(D12, D16): clean laps of earlier dry races at race lap >= 6 (D2) on C-codes supported in
that history, complete pooling by C-code (D3), Huber loss (D4), refitted once per race.
``delta`` is relative to the lowest fitted C-code; the history intercepts ``mu_ir`` are
nuisance parameters.

At an origin, ``mu`` is the Huber location of the partial residuals over the driver's own
clean laps known at t0 (the origin table's ``own_laps``) at race lap >= 6, or over all of
them when the origin is flagged ``mu_fallback`` (D16).

A C-code unsupported in the race's training window (``support``: ``A_max`` is None) is not
fitted, even when it has history: its laps leave the fit, and it takes the prior for
unsupported compounds, built from the supported C-codes' estimates and the nominations.
``mu`` values own laps with the same per-race parameters as the forecast. Forecasts are NaN
when the history design is rank-deficient or no value (fitted or prior) exists for a C-code
of the forecast or of an own lap used for ``mu``.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from f1_strategy import config
from f1_strategy.forecast import support
from f1_strategy.forecast.harness import History
from f1_strategy.simulation.support import SupportThresholds

# Gaussian-consistent MAD factor: the D4 scale rule, as in the M4 analysis (which forecast
# code may not import, L11).
_MAD_TO_SD = 1.4826
MAX_ITER = 100
TOL = 1e-9  # s
# Cap of the fixed-scale fallback in fit_history (D4 implementation note).
MAX_ITER_FIXED = 10_000


@dataclass(frozen=True)
class B2Config:
    reference_age: int
    huber_k: float
    first_training_race_lap: int
    support: SupportThresholds

    @classmethod
    def from_config(cls) -> B2Config:
        model = config.load("model")
        return cls(
            reference_age=model["tyre"]["reference_age"],
            huber_k=model["b2"]["huber_k"],
            first_training_race_lap=model["b2"]["first_training_race_lap"],
            support=SupportThresholds.from_config(model),
        )


@dataclass(frozen=True)
class B2Fit:
    compounds: tuple[str, ...]
    delta: dict[str, float]  # at the reference age, relative to compounds[0]
    d: dict[str, float]
    g: float
    scale: float  # MAD-based SD of the final residuals
    iterations: int
    supported: frozenset[str] | None = None  # None: support not evaluated (all codes used)
    races: tuple = ()  # training races, for the prior


def robust_sd(x: np.ndarray) -> float:
    return float(_MAD_TO_SD * np.median(np.abs(x - np.median(x))))


def design(
    compound: np.ndarray, age: np.ndarray, lap: np.ndarray, compounds: tuple[str, ...], ref: int
) -> np.ndarray:
    """Columns: delta for compounds[1:], d for every compound, then -lap (coefficient g)."""
    u = age.astype(float) - ref
    cols = [(compound == c).astype(float) for c in compounds[1:]]
    cols += [np.where(compound == c, u, 0.0) for c in compounds]
    cols.append(-lap.astype(float))
    return np.column_stack(cols)


def _weighted_within(
    x: np.ndarray, y: np.ndarray, w: np.ndarray, idx: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least squares with one intercept per group, the intercepts absorbed by
    subtracting weighted group means (Frisch-Waugh-Lovell). Returns (coef, intercepts)."""
    sw = np.bincount(idx, w, n)
    xy = np.column_stack([x, y])
    means = np.column_stack([np.bincount(idx, w * v, n) for v in xy.T]) / sw[:, None]
    c = (xy - means[idx]) * np.sqrt(w)[:, None]
    coef = np.linalg.lstsq(c[:, :-1], c[:, -1], rcond=None)[0]
    return coef, np.bincount(idx, w * (y - x @ coef), n) / sw


def fit_history(
    group: np.ndarray,
    compound: np.ndarray,
    age: np.ndarray,
    lap: np.ndarray,
    y: np.ndarray,
    ref: int,
    k: float,
) -> B2Fit | None:
    """Huber fit by IRLS; the scale is the MAD-based SD of the current residuals, re-estimated
    every iteration (D4). ``None`` if the design is rank-deficient (or there are no laps).
    If the joint iteration has not converged after ``MAX_ITER`` (slow convergence or a
    cycle), the scale is frozen at its iteration-``MAX_ITER`` value and IRLS continues with
    that fixed scale, a convex problem, to ``TOL``; ``iterations > MAX_ITER`` marks it.
    Raises if that also fails within ``MAX_ITER_FIXED`` iterations."""
    if y.size == 0:
        return None
    compounds = tuple(sorted(set(compound.tolist())))
    x = design(compound, age, lap, compounds, ref)
    _, idx = np.unique(group, return_inverse=True)
    n = int(idx.max()) + 1
    w = np.ones(y.size)
    centred = (
        x
        - (np.column_stack([np.bincount(idx, v, n) for v in x.T]) / np.bincount(idx)[:, None])[idx]
    )
    if np.linalg.matrix_rank(centred) < x.shape[1]:
        return None
    coef, mu = _weighted_within(x, y, w, idx, n)
    for iterations in range(1, MAX_ITER + 1):  # noqa: B007 (reported after the loop)
        r = y - x @ coef - mu[idx]
        scale = robust_sd(r)
        if scale == 0:  # exact fit
            break
        w = np.minimum(1.0, k * scale / np.maximum(np.abs(r), 1e-300))
        new, mu = _weighted_within(x, y, w, idx, n)
        done = np.max(np.abs(new - coef)) < TOL
        coef = new
        if done:
            break
    else:
        for extra in range(1, MAX_ITER_FIXED + 1):  # noqa: B007 (reported after the loop)
            r = y - x @ coef - mu[idx]
            w = np.minimum(1.0, k * scale / np.maximum(np.abs(r), 1e-300))
            new, mu = _weighted_within(x, y, w, idx, n)
            done = np.max(np.abs(new - coef)) < TOL
            coef = new
            if done:
                break
        else:
            raise RuntimeError(
                f"B2 Huber fit did not converge in {MAX_ITER} + {MAX_ITER_FIXED} iterations"
            )
        iterations = MAX_ITER + extra
    nc = len(compounds)
    return B2Fit(
        compounds=compounds,
        delta={compounds[0]: 0.0, **dict(zip(compounds[1:], coef[: nc - 1].tolist(), strict=True))},
        d=dict(zip(compounds, coef[nc - 1 : 2 * nc - 1].tolist(), strict=True)),
        g=float(coef[-1]),
        scale=robust_sd(y - x @ coef - mu[idx]),
        iterations=iterations,
    )


def huber_location(r: np.ndarray, scale: float, k: float) -> float:
    """Huber M-estimate of location with a fixed scale, by IRLS from the median."""
    m = float(np.median(r))
    if scale == 0:
        return m
    for _ in range(MAX_ITER):
        w = np.minimum(1.0, k * scale / np.maximum(np.abs(r - m), 1e-300))
        new = float(np.sum(w * r) / np.sum(w))
        if abs(new - m) < TOL:
            return new
        m = new
    raise RuntimeError(f"Huber location did not converge in {MAX_ITER} iterations")


def _pace(fit: B2Fit, compound, age, lap, ref: int) -> np.ndarray:
    """delta_c + d_c (a - ref) - g l; NaN for a compound without history."""
    delta = np.array([fit.delta.get(c, np.nan) for c in compound])
    d = np.array([fit.d.get(c, np.nan) for c in compound])
    return delta + d * (np.asarray(age, dtype=float) - ref) - fit.g * np.asarray(lap, dtype=float)


def mu_hat(fit: B2Fit, own_laps, fallback: bool, cfg: B2Config) -> float:
    """Driver level at t0 (D16) from ``(lap_number, compound_code, tyre_age, lap_duration)``
    of the driver's clean laps known at t0, valued with ``fit``'s parameters (in a race:
    ``race_parameters``). NaN when a lap's C-code has no value: such laps are never skipped."""
    rows = [r for r in own_laps if fallback or r[0] >= cfg.first_training_race_lap]
    if not rows or any(r[1] not in fit.d for r in rows):
        return float("nan")
    lap, comp, age, dur = (np.array(v) for v in zip(*rows, strict=True))
    partial = dur.astype(float) - _pace(fit, comp, age, lap, cfg.reference_age)
    return huber_location(partial, fit.scale, cfg.huber_k)


def race_parameters(fit: B2Fit, session_key, nominations: Mapping[int, Mapping[str, str]]) -> B2Fit:
    """delta and d used in one race: fitted values of supported C-codes, and the prior for
    nominated C-codes that are unsupported in the window (absent when no prior exists)."""
    if fit.supported is None:
        return fit
    ok = [c for c in fit.compounds if c in fit.supported]
    delta = {c: fit.delta[c] for c in ok}
    d = {c: fit.d[c] for c in ok}
    current = nominations.get(session_key, {})
    past = [nominations[r] for r in fit.races if r in nominations]
    values = {c: (fit.delta[c], fit.d[c]) for c in ok}
    for code in set(current.values()) - set(ok):
        p = support.prior(code, current, past, ok, values)
        if p is not None:
            delta[code], d[code] = float(p[0]), float(p[1])
    return replace(fit, delta=delta, d=d)


class B2:
    """Walk-forward B2: fitted on the race's history, mu per origin at t0."""

    name = "B2"
    uses_history = True

    def __init__(
        self,
        cfg: B2Config | None = None,
        nominations: Mapping[int, Mapping[str, str]] | None = None,
    ):
        self.cfg = cfg or B2Config.from_config()
        self.nominations = nominations or {}

    def fit(self, history: History | None) -> B2Fit | None:
        races = tuple(dict.fromkeys(history.laps["session_key"].tolist()))
        history, ok = support.supported_history(history, self.cfg.reference_age, self.cfg.support)
        h = history.laps
        fit = fit_history(
            np.array(
                [f"{s}:{d}" for s, d in zip(h["session_key"], h["driver_number"], strict=True)]
            ),
            h["compound_code"].astype(str),
            h["tyre_age"].astype(int),
            h["lap_number"].astype(int),
            h["lap_duration"].astype(float),
            self.cfg.reference_age,
            self.cfg.huber_k,
        )
        if fit is None:
            return None
        return replace(
            fit,
            supported=ok,
            races=races,  # all training races, for the prior
        )

    def predict(self, fitted: B2Fit | None, grid: Mapping[str, np.ndarray]) -> np.ndarray:
        out = np.full(len(grid["stint_lap"]), np.nan)
        if fitted is None:
            return out
        for sk in dict.fromkeys(grid["session_key"].tolist()):
            sel = np.flatnonzero(grid["session_key"] == sk)
            fit = race_parameters(fitted, sk, self.nominations)
            rows = grid["origin_row"][sel]
            mu = {}
            for i, j in zip(*np.unique(rows, return_index=True), strict=True):
                k = sel[j]
                mu[i] = mu_hat(fit, grid["own_laps"][k], bool(grid["mu_fallback"][k]), self.cfg)
            pace = _pace(fit, grid["compound_code"][sel], grid["tyre_age"][sel],
                         grid["lap_number"][sel], self.cfg.reference_age)  # fmt: skip
            out[sel] = np.array([mu[i] for i in rows]) + pace
        return out
