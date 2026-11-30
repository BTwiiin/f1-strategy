"""Exploratory routines on development race laps (M4 notebooks).

Inputs are the column dicts of ``load.race_laps`` / ``load.stints``. All results are
retrospective and in-sample: descriptions of 2023-2024, never forecasts or model comparisons.
"""

import numpy as np

from f1_strategy.analysis import stats
from f1_strategy.simulation.support import SupportProfile, SupportThresholds, a_max

COMPOUNDS = ("C1", "C2", "C3", "C4", "C5")


def values(a: np.ndarray, fill: float = np.nan) -> np.ndarray:
    """Plain float array from a (possibly masked) numeric column."""
    return np.ma.filled(np.ma.asarray(a, dtype=float), fill)


def stint_key(cols: dict[str, np.ndarray]) -> np.ndarray:
    return (cols["session_key"] * 100 + cols["driver_number"]) * 100 + cols["stint_number"]


def driver_race_key(cols: dict[str, np.ndarray]) -> np.ndarray:
    return cols["session_key"] * 100 + cols["driver_number"]


def summarise_by(keys: np.ndarray, x: np.ndarray, trim: float = 0.1) -> dict[str, np.ndarray]:
    """Median, trimmed mean and count of ``x`` per distinct key."""
    levels = np.unique(keys)
    return {
        "key": levels,
        "median": np.array([np.median(x[keys == k]) for k in levels]),
        "trimmed": np.array([stats.trimmed_mean(x[keys == k], trim) for k in levels]),
        "n": np.array([(keys == k).sum() for k in levels]),
    }


def warmup_profile(
    laps: dict[str, np.ndarray], mask: np.ndarray, fit_laps=(6, 15), min_fit_laps: int = 6
) -> dict[str, np.ndarray]:
    """Per stint lap before the fit window: median / trimmed mean of the excess over each
    stint's own later linear trend (``stats.warmup_excess``)."""
    sl, ex = stats.warmup_excess(
        stint_key(laps)[mask],
        laps["stint_lap"][mask],
        values(laps["lap_duration"])[mask],
        fit_laps,
        min_fit_laps,
    )
    return summarise_by(sl, ex)


# --- Per-race fits of the B2 form -------------------------------------------------------


def fit_race(laps: dict[str, np.ndarray], rows: np.ndarray, reference_age: int) -> dict | None:
    """Huber fit of the B2 form on the given rows of one race. ``None`` if rank-deficient."""
    y = values(laps["lap_duration"])[rows]
    x, names = stats.b2_design(
        driver_race_key(laps)[rows],
        laps["compound_code"][rows],
        laps["tyre_age"][rows],
        laps["lap_number"][rows],
        reference_age,
    )
    if np.linalg.matrix_rank(x) < x.shape[1]:
        return None
    coef, scale = stats.huber_fit(x, y)
    return {
        "coef": dict(zip(names, coef, strict=True)),
        "resid": y - x @ coef,
        "scale": scale,
        "x": x,
        "names": names,
    }


def fit_all_races(
    laps: dict[str, np.ndarray],
    train: np.ndarray,
    reference_age: int,
    n_boot: int = 0,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Per race: in-sample B2-form fit on ``train`` rows, with a driver-block bootstrap SE
    of ``g`` (drivers resampled with replacement within the race). Residuals are returned
    aligned to ``laps`` for every clean row of a fitted race (NaN elsewhere)."""
    resid = np.full(laps["lap_number"].size, np.nan)
    out: dict[str, list] = {
        k: []
        for k in (
            "session_key",
            "season",
            "circuit_key",
            "eligible",
            "n_laps",
            "g",
            "g_se",
            "scale",
            *(f"d:{c}" for c in COMPOUNDS),
            *(f"delta:{c}" for c in COMPOUNDS),
        )
    }
    mu: dict[str, list] = {"session_key": [], "driver_number": [], "mu_centred": []}
    rng = np.random.default_rng(seed)
    for sk in np.unique(laps["session_key"][train]):
        rows = np.flatnonzero(train & (laps["session_key"] == sk))
        fit = fit_race(laps, rows, reference_age)
        if fit is None:
            continue
        resid[rows] = fit["resid"]
        g_boot = []
        if n_boot:
            dr = laps["driver_number"][rows]
            drivers = np.unique(dr)
            by_driver = [np.flatnonzero(dr == d) for d in drivers]
            y = values(laps["lap_duration"])[rows]
            for _ in range(n_boot):
                pick = np.concatenate(
                    [by_driver[j] for j in rng.integers(drivers.size, size=drivers.size)]
                )
                # A driver drawn twice keeps one intercept; undrawn drivers' columns are dropped.
                xb = fit["x"][pick]
                xb = xb[:, xb.any(axis=0)]
                if np.linalg.matrix_rank(xb) == xb.shape[1]:
                    g_boot.append(stats.huber_fit(xb, y[pick])[0][-1])  # g is the last column
        c = fit["coef"]
        first = rows[0]
        mus = {int(k[3:]): v for k, v in c.items() if k.startswith("mu:")}
        centre = np.median(list(mus.values()))
        for key, v in mus.items():
            mu["session_key"].append(sk)
            mu["driver_number"].append(key % 100)
            mu["mu_centred"].append(v - centre)
        out["session_key"].append(sk)
        out["season"].append(laps["season"][first])
        out["circuit_key"].append(laps["circuit_key"][first])
        out["eligible"].append(laps["eligible"][first])
        out["n_laps"].append(rows.size)
        out["g"].append(c["g"])
        out["g_se"].append(np.std(g_boot, ddof=1) if len(g_boot) > 1 else np.nan)
        out["scale"].append(fit["scale"])
        comps = sorted({k.split(":")[1] for k in c if k.startswith("d:")})
        for comp in COMPOUNDS:
            out[f"d:{comp}"].append(c.get(f"d:{comp}", np.nan))
            ref_comp = comps[0]
            delta = 0.0 if comp == ref_comp else c.get(f"delta:{comp}", np.nan)
            out[f"delta:{comp}"].append(delta if comp in comps else np.nan)
    res = {k: np.array(v) for k, v in out.items()}
    res["resid"] = resid
    res["mu"] = {k: np.array(v) for k, v in mu.items()}
    return res


def edition_pairs(
    races: dict[str, np.ndarray], field: str, se_field: str | None = None
) -> dict[str, np.ndarray]:
    """Circuits with one race in each season of the table: values (and SEs) per season."""
    seasons = np.unique(races["season"])
    if seasons.size != 2:
        raise ValueError("edition pairs need exactly two seasons")
    a, b = seasons
    ck_a = races["circuit_key"][races["season"] == a]
    ck_b = races["circuit_key"][races["season"] == b]
    common = [
        k for k in np.intersect1d(ck_a, ck_b) if (ck_a == k).sum() == 1 and (ck_b == k).sum() == 1
    ]

    def pick(season, key, f):
        return races[f][(races["season"] == season) & (races["circuit_key"] == key)][0]

    out = {
        "circuit_key": np.array(common),
        "x_a": np.array([pick(a, k, field) for k in common]),
        "x_b": np.array([pick(b, k, field) for k in common]),
    }
    if se_field:
        out["se_a"] = np.array([pick(a, k, se_field) for k in common])
        out["se_b"] = np.array([pick(b, k, se_field) for k in common])
    ok = np.isfinite(out["x_a"]) & np.isfinite(out["x_b"])
    return {k: v[ok] for k, v in out.items()}


# --- Support -------------------------------------------------------------------------------


def support_profile(
    laps: dict[str, np.ndarray], mask: np.ndarray, reference_age: int, max_age: int = 80
) -> SupportProfile:
    """Pooled compound x tyre-age support (distinct stints / races with clean laps)."""
    cells = stats.cell_support(
        (laps["compound_code"][mask], laps["tyre_age"][mask]),
        stint_key(laps)[mask],
        laps["session_key"][mask],
    )
    stints = {c: [cells.get((c, a), (0, 0))[0] for a in range(1, max_age + 1)] for c in COMPOUNDS}
    races = {c: [cells.get((c, a), (0, 0))[1] for a in range(1, max_age + 1)] for c in COMPOUNDS}
    return SupportProfile(reference_age, stints, races, circuit_races=0)


def supported_run_end(profile: SupportProfile, th: SupportThresholds) -> dict[str, int | None]:
    return {c: a_max(profile, c, th) for c in COMPOUNDS}


def phase_support(
    laps: dict[str, np.ndarray],
    mask: np.ndarray,
    reference_age: int,
    age_width: int,
    n_phase: int,
) -> dict[tuple, tuple[int, int]]:
    """Distinct stints / races per (compound, age band, phase band) cell; phase bands from
    the race lap relative to the scheduled distance."""
    return stats.cell_support(
        (
            laps["compound_code"][mask],
            stats.age_band(laps["tyre_age"][mask], reference_age, age_width),
            stats.phase_band(laps["lap_number"][mask], laps["scheduled_race_laps"][mask], n_phase),
        ),
        stint_key(laps)[mask],
        laps["session_key"][mask],
    )


# --- Effects and heterogeneity -------------------------------------------------------------


def clustered_mean_ci(
    x: np.ndarray, clusters: np.ndarray, n_boot: int = 500, seed: int = 0, level: float = 0.9
) -> tuple[float, float, float]:
    """Mean with a cluster-bootstrap percentile interval."""
    boot = stats.cluster_bootstrap(lambda idx: x[idx].mean(), clusters, n_boot, seed)
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(boot, a)), float(np.quantile(boot, 1 - a))


def binned_means(
    x: np.ndarray, y: np.ndarray, edges: list[float], clusters: np.ndarray, **ci
) -> dict[str, np.ndarray]:
    """Mean of ``y`` per bin of ``x`` with race-cluster intervals (bins ``[lo, hi)``)."""
    out: dict[str, list] = {"lo": [], "hi": [], "n": [], "mean": [], "ci_lo": [], "ci_hi": []}
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (x >= lo) & (x < hi)
        if m.sum() < 2 or np.unique(clusters[m]).size < 2:
            continue
        mean, cl, ch = clustered_mean_ci(y[m], clusters[m], **ci)
        for k, v in zip(out, (lo, hi, int(m.sum()), mean, cl, ch), strict=True):
            out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}


def stint_slopes(
    laps: dict[str, np.ndarray], mask: np.ndarray, y: np.ndarray, min_laps: int
) -> dict[str, np.ndarray]:
    """Per stint: OLS slope of ``y`` on tyre age over the masked rows (stints with at least
    ``min_laps`` rows), with the stint's descriptors."""
    key = stint_key(laps)[mask]
    age, yy = laps["tyre_age"][mask].astype(float), y[mask]
    rows = np.flatnonzero(mask)
    out: dict[str, list] = {
        k: []
        for k in (
            "slope",
            "n",
            "session_key",
            "season",
            "team_name",
            "compound_code",
            "end_type",
            "stint_len",
            "is_final",
            "stint_index",
            "laps_remaining_at_start",
        )
    }
    for k in np.unique(key):
        m = key == k
        if m.sum() < min_laps or np.ptp(age[m]) == 0:
            continue
        first = rows[m][0]
        out["slope"].append(np.polyfit(age[m], yy[m], 1)[0])
        out["n"].append(int(m.sum()))
        for f in list(out)[2:]:
            out[f].append(laps[f][first])
    return {k: np.array(v) for k, v in out.items()}


def variance_share(groups: np.ndarray, x: np.ndarray) -> dict[str, float]:
    """One-way random-effects decomposition (ANOVA moments, unbalanced groups)."""
    levels, idx = np.unique(groups, return_inverse=True)
    n_i = np.bincount(idx)
    keep = n_i[idx] >= 2
    levels, idx = np.unique(groups[keep], return_inverse=True)
    x = x[keep]
    n_i = np.bincount(idx)
    k, n = levels.size, x.size
    means = np.bincount(idx, x) / n_i
    ssb = np.sum(n_i * (means - x.mean()) ** 2)
    ssw = np.sum((x - means[idx]) ** 2)
    msb, msw = ssb / (k - 1), ssw / (n - k)
    n0 = (n - np.sum(n_i**2) / n) / (k - 1)
    between = max((msb - msw) / n0, 0.0)
    return {
        "between_var": between,
        "within_var": msw,
        "share": between / (between + msw),
        "groups": int(k),
        "n": int(n),
    }
