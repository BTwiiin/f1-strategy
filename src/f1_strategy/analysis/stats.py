"""Statistics for the M4 exploratory analysis (numpy only).

Sign convention as in docs/scope.md: the B2 form is
``lap_time = mu_ir + delta_c + d_c * (a - ref) - g * l``, so a positive ``g`` means the car
gets faster each lap.
"""

from collections.abc import Callable

import numpy as np

_MAD_TO_SD = 1.4826


def robust_sd(x: np.ndarray) -> float:
    """Gaussian-consistent scale from the median absolute deviation."""
    x = np.asarray(x, dtype=float)
    return float(_MAD_TO_SD * np.median(np.abs(x - np.median(x))))


def trimmed_mean(x: np.ndarray, prop: float = 0.1) -> float:
    """Mean after dropping ``prop`` of the observations from each tail."""
    x = np.sort(np.asarray(x, dtype=float))
    k = int(np.floor(prop * x.size))
    return float(x[k : x.size - k].mean())


def huber_fit(
    x: np.ndarray, y: np.ndarray, k: float = 1.345, max_iter: int = 100, tol: float = 1e-10
) -> tuple[np.ndarray, float]:
    """Huber M-estimate by iteratively reweighted least squares; the scale is the MAD-based
    SD of the current residuals. Returns ``(coef, scale)``."""
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    scale = robust_sd(y - x @ coef)
    for _ in range(max_iter):
        r = y - x @ coef
        scale = robust_sd(r)
        if scale == 0:
            break
        w = np.minimum(1.0, k * scale / np.maximum(np.abs(r), 1e-300))
        sw = np.sqrt(w)
        new = np.linalg.lstsq(x * sw[:, None], y * sw, rcond=None)[0]
        done = np.max(np.abs(new - coef)) < tol
        coef = new
        if done:
            break
    return coef, scale


def b2_design(
    driver_race: np.ndarray,
    compound: np.ndarray,
    age: np.ndarray,
    lap: np.ndarray,
    reference_age: int,
) -> tuple[np.ndarray, list[str]]:
    """Design matrix of the B2 form: one-hot driver-race intercepts, compound offsets
    relative to the first compound (sorted), per-compound linear tyre-age slopes about the
    reference age, and ``-lap`` (its coefficient is ``g``)."""
    dr_levels, dr_idx = np.unique(driver_race, return_inverse=True)
    comps = sorted(set(compound.tolist()))
    u = age.astype(float) - reference_age
    cols = [np.eye(dr_levels.size)[dr_idx]]
    names = [f"mu:{v}" for v in dr_levels]
    for c in comps[1:]:
        cols.append((compound == c).astype(float)[:, None])
        names.append(f"delta:{c}")
    for c in comps:
        cols.append(np.where(compound == c, u, 0.0)[:, None])
        names.append(f"d:{c}")
    cols.append(-lap.astype(float)[:, None])
    names.append("g")
    return np.hstack(cols), names


def within(v: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Subtract group means (absorbs group fixed effects, Frisch-Waugh-Lovell)."""
    v = np.asarray(v, dtype=float)
    flat = v.ndim == 1
    v2 = v[:, None] if flat else v
    _, idx = np.unique(groups, return_inverse=True)
    sums = np.zeros((idx.max() + 1, v2.shape[1]))
    np.add.at(sums, idx, v2)
    counts = np.bincount(idx)[:, None]
    out = v2 - (sums / counts)[idx]
    return out[:, 0] if flat else out


def cluster_ols(
    x: np.ndarray, y: np.ndarray, clusters: np.ndarray, df_columns: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients with cluster-robust (CR1) standard errors. ``df_columns`` overrides
    the column count in the small-sample factor (e.g. when fixed effects were absorbed)."""
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    e = y - x @ coef
    bread = np.linalg.pinv(x.T @ x)
    _, idx = np.unique(clusters, return_inverse=True)
    scores = np.zeros((idx.max() + 1, x.shape[1]))
    np.add.at(scores, idx, x * e[:, None])
    meat = scores.T @ scores
    n, k, g = x.shape[0], df_columns or x.shape[1], scores.shape[0]
    factor = g / (g - 1) * (n - 1) / max(n - k, 1)
    cov = factor * bread @ meat @ bread
    return coef, np.sqrt(np.diag(cov))


def warmup_excess(
    stint: np.ndarray,
    stint_lap: np.ndarray,
    y: np.ndarray,
    fit_laps: tuple[int, int],
    min_fit_laps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Excess of early stint laps over the stint's own linear trend fitted on
    ``fit_laps`` (inclusive), extrapolated backwards. Stints with fewer than
    ``min_fit_laps`` laps in the fit window are skipped. Returns ``(stint_lap, excess)``
    for laps before the window."""
    lo, hi = fit_laps
    order = np.lexsort((stint_lap, stint))
    stint, stint_lap, y = stint[order], stint_lap[order], y[order]
    bounds = np.flatnonzero(np.diff(stint)) + 1
    out_lap, out_ex = [], []
    for s_lap, s_y in zip(np.split(stint_lap, bounds), np.split(y, bounds), strict=True):
        fit = (s_lap >= lo) & (s_lap <= hi)
        early = s_lap < lo
        if fit.sum() < min_fit_laps or not early.any():
            continue
        b, a = np.polyfit(s_lap[fit].astype(float), s_y[fit], 1)
        out_lap.append(s_lap[early])
        out_ex.append(s_y[early] - (a + b * s_lap[early]))
    if not out_lap:
        return np.array([], dtype=int), np.array([])
    return np.concatenate(out_lap), np.concatenate(out_ex)


def reference_age(
    laps: np.ndarray, median: np.ndarray, trimmed: np.ndarray, tol: float, fit_start: int
) -> int:
    """First lap from which both summaries stay within ``tol`` up to the fit window; the
    fit-window start when even the last early lap fails."""
    order = np.argsort(laps)
    ok = (np.abs(median) <= tol) & (np.abs(trimmed) <= tol)
    ref = fit_start
    for lap, flat in zip(laps[order][::-1], ok[order][::-1], strict=True):
        if not flat:
            break
        ref = int(lap)
    return ref


def pooled_edition_variance(
    x_a: np.ndarray, x_b: np.ndarray, se2_a: np.ndarray, se2_b: np.ndarray
) -> tuple[float, float]:
    """Method-of-moments components for ``x_{c,e} = theta_c + eta_{c,e} + error`` from one
    pair of editions per circuit, pooled over circuits:

    - ``tau2`` (between-circuit variance) = covariance of the two editions;
    - ``sigma2_edition`` = (variance of the centred difference - mean sampling variance) / 2.

    Centring the difference removes a common season shift. Both are clipped at zero."""
    d = x_b - x_a
    sigma2 = (np.var(d, ddof=1) - np.mean(se2_a + se2_b)) / 2
    tau2 = np.cov(x_a, x_b, ddof=1)[0, 1]
    return max(float(tau2), 0.0), max(float(sigma2), 0.0)


def eb_weight(tau2: float, sigma2_edition: float, se2: float, n_editions: int) -> float:
    """Weight on a circuit's mean of ``n_editions`` past editions against the global value:
    ``tau2 / (tau2 + (sigma2_edition + se2) / n)``; zero when ``tau2`` is zero."""
    if tau2 <= 0:
        return 0.0
    return tau2 / (tau2 + (sigma2_edition + se2) / n_editions)


def lag1_autocorr(group: np.ndarray, index: np.ndarray, values: np.ndarray) -> float:
    """Pooled correlation of consecutive values (index step 1) within groups."""
    order = np.lexsort((index, group))
    g, i, v = group[order], index[order], values[order]
    pair = (g[1:] == g[:-1]) & (i[1:] - i[:-1] == 1)
    if pair.sum() < 3:
        return float("nan")
    return float(np.corrcoef(v[:-1][pair], v[1:][pair])[0, 1])


def age_band(age: np.ndarray, start: int, width: int) -> np.ndarray:
    return (np.asarray(age) - start) // width


def phase_band(lap: np.ndarray, race_laps: np.ndarray, n: int) -> np.ndarray:
    """Race-phase band ``0..n-1`` of a lap from the scheduled distance."""
    return np.minimum(n - 1, ((np.asarray(lap) - 1) * n) // np.asarray(race_laps))


def cell_support(
    keys: tuple[np.ndarray, ...], stint: np.ndarray, race: np.ndarray
) -> dict[tuple, tuple[int, int]]:
    """Distinct stints and distinct races per cell of the key columns."""
    cells: dict[tuple, tuple[set, set]] = {}
    for *k, s, r in zip(*keys, stint, race, strict=True):
        key = tuple(x.item() if hasattr(x, "item") else x for x in k)
        stints, races = cells.setdefault(key, (set(), set()))
        stints.add(s.item() if hasattr(s, "item") else s)
        races.add(r.item() if hasattr(r, "item") else r)
    return {k: (len(s), len(r)) for k, (s, r) in cells.items()}


def cluster_bootstrap(
    stat: Callable[[np.ndarray], float], clusters: np.ndarray, n_boot: int, seed: int
) -> np.ndarray:
    """Statistic on ``n_boot`` resamples of whole clusters (row indices passed to ``stat``)."""
    rng = np.random.default_rng(seed)
    levels, idx = np.unique(clusters, return_inverse=True)
    rows = np.split(np.argsort(idx, kind="stable"), np.cumsum(np.bincount(idx))[:-1])
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(levels.size, size=levels.size)
        out[b] = stat(np.concatenate([rows[j] for j in pick]))
    return out
