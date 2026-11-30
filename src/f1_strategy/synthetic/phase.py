"""Stint-order experiment E1 (docs/stint_order.md, step 2): false-positive rate of the
tyre-age x race-phase term under the shared driver-race intercept when no true interaction
exists.

Fitted per data set, on clean laps (lap 1, in-laps and out-laps removed), after subtracting
an assumed trend curvature ``h``::

    lap_time + h * (l - 1)**2 = mu_ir + delta_c + d_c * u + gamma_c * u * (l - L/2) - g * l

with ``u = a - reference age``. Driver-race intercepts are absorbed by demeaning; standard
errors are clustered by race. A false positive is ``|gamma_c / se| > z`` for any compound.
"""

from dataclasses import replace

import numpy as np

from f1_strategy.analysis.stats import cluster_ols, within
from f1_strategy.synthetic.generator import SyntheticConfig, SyntheticRaceData, generate_laps

Z_95 = 1.959964


def fit_phase_model(
    data: SyntheticRaceData,
    compounds: tuple[str, ...],
    reference_age: int,
    race_laps: int,
    assumed_curvature: float = 0.0,
) -> dict:
    m = (data.lap > 1) & ~data.is_in_lap & ~data.is_out_lap
    lap = data.lap[m].astype(float)
    comp = data.compound[m]
    u = data.tyre_age[m] - reference_age
    lc = lap - race_laps / 2
    y = data.lap_time[m] + assumed_curvature * (lap - 1) ** 2
    cols = [(comp == c).astype(float) for c in compounds[1:]]
    cols += [np.where(comp == c, u, 0.0) for c in compounds]
    cols += [np.where(comp == c, u * lc, 0.0) for c in compounds]
    cols.append(-lap)
    groups = data.race_id[m] * (data.driver_id.max() + 1) + data.driver_id[m]
    x = within(np.column_stack(cols), groups)
    n_groups = np.unique(groups).size
    coef, se = cluster_ols(x, within(y, groups), data.race_id[m], x.shape[1] + n_groups)
    n = len(compounds)
    sl = slice(n - 1 + n, n - 1 + 2 * n)
    return {"gamma": coef[sl], "se": se[sl], "g": coef[-1]}


def false_positive_rate(
    cfg: SyntheticConfig, assumed_curvature: float, n_seeds: int, z: float = Z_95
) -> dict:
    """Share of per-compound tests rejecting ``gamma_c = 0`` over seeds ``0..n_seeds-1``."""
    rejections, gammas = 0, []
    for seed in range(n_seeds):
        c = replace(cfg, seed=seed)
        fit = fit_phase_model(
            generate_laps(c), c.compounds, c.reference_age, c.race_laps, assumed_curvature
        )
        rejections += int(np.sum(np.abs(fit["gamma"] / fit["se"]) > z))
        gammas.append(fit["gamma"])
    tests = n_seeds * len(cfg.compounds)
    return {
        "rate": rejections / tests,
        "tests": tests,
        "mean_gamma": np.mean(gammas, axis=0).round(8).tolist(),
    }
