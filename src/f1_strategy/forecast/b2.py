"""Structural baseline B2 (docs/scope.md, Pace model; docs/forecasting.md, Model ladder).

``lap_time = mu_ir + delta_c + d_c * (a - ref) - g * l``, with ``ref`` the reference tyre
age (D1) and linear tyre-age effects. ``delta_c``, ``d_c`` and ``g`` come from history only
(D12, D16): clean laps of earlier dry races at race lap >= 6 (D2), complete pooling by
C-code (D3), Huber loss (D4), refitted once per race. ``delta`` is relative to the lowest
C-code in history; the history intercepts ``mu_ir`` are nuisance parameters.

At an origin, ``mu`` is the Huber location of the partial residuals over the driver's own
clean laps known at t0 (the origin table's ``own_laps``) at race lap >= 6, or over all of
them when the origin is flagged ``mu_fallback`` (D16). Forecasts are NaN when the history
design is rank-deficient or the compound has no history.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from f1_strategy import config
from f1_strategy.forecast.harness import History

# Gaussian-consistent MAD factor: the D4 scale rule, as in the M4 analysis (which forecast
# code may not import, L11).
_MAD_TO_SD = 1.4826
MAX_ITER = 100
TOL = 1e-9  # s


@dataclass(frozen=True)
class B2Config:
    reference_age: int
    huber_k: float
    first_training_race_lap: int

    @classmethod
    def from_config(cls) -> B2Config:
        model = config.load("model")
        return cls(
            reference_age=model["tyre"]["reference_age"],
            huber_k=model["b2"]["huber_k"],
            first_training_race_lap=model["b2"]["first_training_race_lap"],
        )


@dataclass(frozen=True)
class B2Fit:
    compounds: tuple[str, ...]
    delta: dict[str, float]  # at the reference age, relative to compounds[0]
    d: dict[str, float]
    g: float
    scale: float  # MAD-based SD of the final residuals
    iterations: int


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
    every iteration (D4). ``None`` if the design is rank-deficient (or there are no laps);
    raises if IRLS does not converge."""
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
        raise RuntimeError(f"B2 Huber fit did not converge in {MAX_ITER} iterations")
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
    of the driver's clean laps known at t0. Laps on a compound without history are skipped."""
    rows = [r for r in own_laps if fallback or r[0] >= cfg.first_training_race_lap]
    rows = [r for r in rows if r[1] in fit.d]
    if not rows:
        return float("nan")
    lap, comp, age, dur = (np.array(v) for v in zip(*rows, strict=True))
    partial = dur.astype(float) - _pace(fit, comp, age, lap, cfg.reference_age)
    return huber_location(partial, fit.scale, cfg.huber_k)


class B2:
    """Walk-forward B2: fitted on the race's history, mu per origin at t0."""

    name = "B2"
    uses_history = True

    def __init__(self, cfg: B2Config | None = None):
        self.cfg = cfg or B2Config.from_config()

    def fit(self, history: History | None) -> B2Fit | None:
        h = history.laps
        return fit_history(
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

    def predict(self, fitted: B2Fit | None, grid: Mapping[str, np.ndarray]) -> np.ndarray:
        n = len(grid["stint_lap"])
        if fitted is None:
            return np.full(n, np.nan)
        rows = grid["origin_row"]
        mu = {}
        for i in np.unique(rows):
            first = int(np.flatnonzero(rows == i)[0])
            mu[i] = mu_hat(
                fitted, grid["own_laps"][first], bool(grid["mu_fallback"][first]), self.cfg
            )
        pace = _pace(fitted, grid["compound_code"], grid["tyre_age"], grid["lap_number"],
                     self.cfg.reference_age)  # fmt: skip
        return np.array([mu[i] for i in rows]) + pace
