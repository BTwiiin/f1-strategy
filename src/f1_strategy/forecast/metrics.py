"""Forecast metrics (docs/forecasting.md, Metrics; D17) and the Δ_NI re-check (D19).

Inputs are arrays aligned to target rows (one row per clean target lap of an origin): the
error (forecast minus observed), the origin, the race and the stint lap. Every function
expects the rows of one common scored set (``common_set``); a NaN error is a programming
error, not a missing forecast. Pure numpy; nothing here reads data.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from f1_strategy import config


@dataclass(frozen=True)
class MetricsConfig:
    """Pre-registered metric settings (D17, D19), locked once real errors exist."""

    horizons: tuple[int, ...]
    max_stint_lap: int
    post_stop_laps: int
    post_stop_min_laps: int
    post_stop_max_stint_lap: int
    slope_min_laps: int
    censoring_window: int
    bootstrap_samples: int
    bootstrap_seed: int
    ci_level: float
    noninferiority_margin: float
    noninferiority_power: float
    noninferiority_horizons: tuple[int, ...]

    @classmethod
    def from_config(cls) -> MetricsConfig:
        ev = config.load("evaluation")
        fc, met, ab = ev["forecast"], ev["metrics"], ev["ablation"]
        return cls(
            horizons=tuple(fc["horizons"]),
            max_stint_lap=fc["max_stint_lap"],
            post_stop_laps=met["post_stop_laps"],
            post_stop_min_laps=met["post_stop_min_laps"],
            post_stop_max_stint_lap=met["post_stop_max_stint_lap"],
            slope_min_laps=met["slope_min_laps"],
            censoring_window=met["censoring_common_window"],
            bootstrap_samples=met["bootstrap_samples"],
            bootstrap_seed=met["bootstrap_seed"],
            ci_level=ab["ci_level"],
            noninferiority_margin=ab["noninferiority_margin_s"],
            noninferiority_power=ab["noninferiority_power"],
            noninferiority_horizons=tuple(ab["noninferiority_horizons"]),
        )


def interval_z(level: float) -> float:
    """z of the two-sided normal-approximation interval at ``level`` (1.645 for 0.90)."""
    return NormalDist().inv_cdf(1 - (1 - level) / 2)


def common_set(*forecasts: np.ndarray) -> np.ndarray:
    """Rows scored by every rung: the forecast is finite in all of them (D17)."""
    return np.logical_and.reduce([np.isfinite(f) for f in forecasts])


def _check(err: np.ndarray) -> None:
    if np.isnan(err).any():
        raise ValueError("NaN error: restrict to the common scored set first")


def pooled(err: np.ndarray, stint_lap: np.ndarray, h: int) -> tuple[float, float, int]:
    """Lap-pooled MAE, RMSE and target count at stint laps <= h (the D9 metric)."""
    _check(err)
    e = err[stint_lap <= h]
    return float(np.abs(e).mean()), float(np.sqrt(np.mean(e**2))), int(e.size)


def by_stint_lap(err: np.ndarray, stint_lap: np.ndarray, max_stint_lap: int) -> dict:
    """MAE, RMSE and count per stint lap up to ``max_stint_lap`` (laps with targets only)."""
    _check(err)
    laps = np.unique(stint_lap[stint_lap <= max_stint_lap])
    e = [err[stint_lap == j] for j in laps]
    return {
        "stint_lap": laps,
        "n": np.array([x.size for x in e]),
        "mae": np.array([np.abs(x).mean() for x in e]),
        "rmse": np.array([np.sqrt(np.mean(x**2)) for x in e]),
    }


def origin_weighted_mae(
    err: np.ndarray, origin: np.ndarray, stint_lap: np.ndarray, h: int
) -> float:
    """Secondary metric (D17): mean over origins of each origin's MAE at stint laps <= h."""
    _check(err)
    m = stint_lap <= h
    ids, idx = np.unique(origin[m], return_inverse=True)
    sums = np.bincount(idx, np.abs(err[m]))
    return float(np.mean(sums / np.bincount(idx)))


def _first_by_origin(origin: np.ndarray, stint_lap: np.ndarray) -> list[np.ndarray]:
    """Row indices per origin, ordered by stint lap."""
    order = np.lexsort((stint_lap, origin))
    bounds = np.flatnonzero(np.diff(origin[order])) + 1
    return np.split(order, bounds)


def post_stop_error(
    pred: np.ndarray,
    obs: np.ndarray,
    origin: np.ndarray,
    stint_lap: np.ndarray,
    n_laps: int,
    min_laps: int,
    max_stint_lap: int,
) -> dict[str, np.ndarray]:
    """Per origin: predicted minus observed mean of its first ``n_laps`` clean targets at
    stint laps <= ``max_stint_lap`` (origins with fewer than ``min_laps`` such targets are
    skipped)."""
    ids, errors = [], []
    early = stint_lap <= max_stint_lap
    for rows in _first_by_origin(origin, stint_lap):
        first = rows[early[rows]][:n_laps]
        if first.size >= min_laps:
            ids.append(origin[rows[0]])
            errors.append(pred[first].mean() - obs[first].mean())
    return {"origin": np.array(ids), "error": np.array(errors)}


def degradation_error(
    pred: np.ndarray,
    obs: np.ndarray,
    origin: np.ndarray,
    stint_lap: np.ndarray,
    min_laps: int,
) -> dict[str, np.ndarray]:
    """Per origin: predicted minus observed OLS slope over stint lap on the same targets, for
    origins with at least ``min_laps`` targets spanning at least ``min_laps`` stint laps.
    Both are net slopes (the common trend included): forecasts with the true degradation
    and the true ``g`` have zero expected error."""
    ids, errors = [], []
    for rows in _first_by_origin(origin, stint_lap):
        laps = stint_lap[rows].astype(float)
        if rows.size >= min_laps and laps.max() - laps.min() + 1 >= min_laps:
            ids.append(origin[rows[0]])
            errors.append(np.polyfit(laps, pred[rows], 1)[0] - np.polyfit(laps, obs[rows], 1)[0])
    return {"origin": np.array(ids), "error": np.array(errors)}


def censoring_diagnostic(
    err: np.ndarray,
    origin: np.ndarray,
    stint_lap: np.ndarray,
    end_type: np.ndarray,
    reached: np.ndarray,
    h: int,
    window: int,
) -> list[dict]:
    """H8 (descriptive): for each stint end type, origins that reached h against those that
    did not, with the lap-pooled MAE at stint laps <= h and in the common window."""
    _check(err)
    rows = []
    for et in sorted(set(end_type.tolist())):
        for r in (True, False):
            m = (end_type == et) & (reached == r)
            if not m.any():
                continue
            in_h, in_w = m & (stint_lap <= h), m & (stint_lap <= window)
            rows.append(
                {
                    "end_type": et,
                    "reached": r,
                    "origins": int(np.unique(origin[m]).size),
                    "laps_h": int(in_h.sum()),
                    "mae_h": float(np.abs(err[in_h]).mean()) if in_h.any() else float("nan"),
                    "laps_window": int(in_w.sum()),
                    "mae_window": float(np.abs(err[in_w]).mean()) if in_w.any() else float("nan"),
                }
            )
    return rows


def _race_sums(values: np.ndarray, race: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _, idx = np.unique(race, return_inverse=True)
    return np.bincount(idx, values), np.bincount(idx).astype(float)


def _resample(n_races: int, n_boot: int, seed: int) -> np.ndarray:
    """Race-count matrix (n_boot, n_races) of a race-cluster bootstrap."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(n_races, size=(n_boot, n_races))
    return np.stack([np.bincount(p, minlength=n_races) for p in picks])


def race_cluster_mae(
    abs_err: np.ndarray, race: np.ndarray, n_boot: int, seed: int, level: float = 0.9
) -> tuple[float, float, float, float]:
    """Lap-pooled MAE: (estimate, lower, upper, SD), with the D19 interval: estimate ± z × the
    race-cluster bootstrap SD. With about 20 races it is approximate (D17)."""
    s, n = _race_sums(abs_err, race)
    w = _resample(s.size, n_boot, seed)
    sd = float(((w @ s) / (w @ n)).std(ddof=1))
    est = float(s.sum() / n.sum())
    z = interval_z(level)
    return est, est - z * sd, est + z * sd, sd


def paired_mae_difference(
    abs_a: np.ndarray,
    abs_b: np.ndarray,
    race: np.ndarray,
    n_boot: int,
    seed: int,
    level: float = 0.9,
) -> dict[str, float]:
    """MAE(a) - MAE(b) on the same target rows with the D19 interval: estimate ± z × SD from a
    paired race-cluster bootstrap (both models resampled with the same races)."""
    s, n = _race_sums(abs_a - abs_b, race)
    w = _resample(s.size, n_boot, seed)
    sd = float(((w @ s) / (w @ n)).std(ddof=1))
    est = float(s.sum() / n.sum())
    z = interval_z(level)
    return {"estimate": est, "lower": est - z * sd, "upper": est + z * sd, "sd": sd}


def noninferiority_check(
    sd_by_horizon: Mapping[int, float], margin: float, level: float, power: float
) -> dict:
    """D19: Δ_NI is adequately powered when (z of the ``level`` interval + z(``power``)) × the
    largest paired-difference SD is within the margin: at zero true deterioration the upper
    bound of the D19 interval then lies within the margin with probability ``power``. The
    margin is never widened; otherwise every non-inferiority result is labelled
    underpowered (and a non-inferiority failure still fails D9)."""
    max_sd = max(sd_by_horizon.values())
    z = interval_z(level) + NormalDist().inv_cdf(power)
    powered = z * max_sd <= margin
    return {
        "sd": dict(sd_by_horizon),
        "max_sd": max_sd,
        "z": z,
        "margin": margin,
        "powered": powered,
        "label": "" if powered else "underpowered",
    }
