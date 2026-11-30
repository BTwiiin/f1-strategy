import numpy as np
import pytest

from f1_strategy.analysis import stats


def test_robust_sd_matches_gaussian_scale():
    x = np.random.default_rng(0).normal(0, 2.0, 200_000)
    assert stats.robust_sd(x) == pytest.approx(2.0, rel=0.01)


def test_trimmed_mean_drops_tails():
    x = np.array([-100.0, 1, 2, 3, 4, 5, 6, 7, 8, 1000])
    assert stats.trimmed_mean(x, 0.1) == pytest.approx(4.5)
    assert stats.trimmed_mean(x, 0.0) == pytest.approx(x.mean())


def test_huber_fit_resists_outliers_and_matches_ols_without_them():
    rng = np.random.default_rng(1)
    x = np.column_stack([np.ones(500), rng.normal(size=500)])
    y = x @ np.array([1.0, 2.0]) + rng.normal(0, 0.1, 500)
    ols = np.linalg.lstsq(x, y, rcond=None)[0]
    coef, scale = stats.huber_fit(x, y)
    assert coef == pytest.approx(ols, abs=1e-3)
    assert scale == pytest.approx(0.1, rel=0.15)
    y_bad = y.copy()
    y_bad[:25] += 20.0
    coef_bad, _ = stats.huber_fit(x, y_bad)
    assert coef_bad == pytest.approx([1.0, 2.0], abs=0.03)


def test_b2_design_recovers_known_parameters():
    rng = np.random.default_rng(2)
    rows = []
    for dr in range(30):
        mu = rng.normal(90, 0.5)
        pit = rng.integers(15, 35)
        for lap in range(2, 51):
            first = lap <= pit
            comp = "C3" if first else "C2"
            age = lap if first else lap - pit
            rows.append((dr, comp, age, lap, mu))
    dr, comp, age, lap, mu = (np.array(c) for c in zip(*rows, strict=True))
    truth = {"C2": (0.4, 0.03), "C3": (0.0, 0.07)}
    y = (
        mu
        + np.array([truth[c][0] for c in comp])
        + np.array([truth[c][1] for c in comp]) * (age - 3)
        - 0.06 * lap
        + rng.normal(0, 0.05, len(lap))
    )
    x, names = stats.b2_design(dr, comp, age, lap, reference_age=3)
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    est = dict(zip(names, coef, strict=True))
    assert np.linalg.matrix_rank(x) == x.shape[1]
    assert est["g"] == pytest.approx(0.06, abs=0.005)
    assert est["d:C2"] == pytest.approx(0.03, abs=0.005)
    assert est["d:C3"] == pytest.approx(0.07, abs=0.005)
    assert est["delta:C3"] - 0 == pytest.approx(-0.4, abs=0.05)  # C2 is the reference


def test_cluster_ols_se_grows_with_within_cluster_correlation():
    rng = np.random.default_rng(3)
    n_c, m = 40, 50
    cl = np.repeat(np.arange(n_c), m)
    x = np.column_stack([np.ones(n_c * m), np.repeat(rng.normal(size=n_c), m)])
    y = 1 + 0.5 * x[:, 1] + np.repeat(rng.normal(0, 1, n_c), m) + rng.normal(0, 0.1, n_c * m)
    coef, se = stats.cluster_ols(x, y, cl)
    naive = np.sqrt(np.diag(np.linalg.inv(x.T @ x)) * np.var(y - x @ coef))
    assert se[1] > 3 * naive[1]
    assert coef[1] == pytest.approx(0.5, abs=4 * se[1])


def test_within_removes_group_means():
    g = np.array([0, 0, 1, 1, 1])
    v = np.array([[1.0, 3.0, 2.0, 4.0, 6.0]]).T
    out = stats.within(v, g)
    assert out[:, 0] == pytest.approx([-1, 1, -2, 0, 2])


def test_warmup_excess_relative_to_later_trend():
    # Stint laps 1..15 on a line 0.05/lap, with lap 2 0.3 s slow and lap 3 0.02 s slow.
    stint = np.repeat([0, 1], 15)
    lap = np.tile(np.arange(1, 16), 2)
    y = 80 + 0.05 * lap
    y[lap == 2] += 0.3
    y[lap == 3] += 0.02
    laps, excess = stats.warmup_excess(stint, lap, y, fit_laps=(6, 15), min_fit_laps=6)
    assert set(laps) == {1, 2, 3, 4, 5}
    assert excess[laps == 2] == pytest.approx([0.3, 0.3])
    assert excess[laps == 4] == pytest.approx([0.0, 0.0], abs=1e-9)


def test_warmup_excess_skips_stints_without_enough_fit_laps():
    stint = np.zeros(8, dtype=int)
    lap = np.arange(1, 9)
    laps, excess = stats.warmup_excess(stint, lap, lap * 1.0, fit_laps=(6, 15), min_fit_laps=6)
    assert laps.size == 0 and excess.size == 0


def test_reference_age_is_first_contiguously_flat_lap():
    laps = np.array([1, 2, 3, 4, 5])
    med = np.array([0.9, 0.08, 0.01, -0.02, 0.0])
    trim = np.array([1.0, 0.04, 0.03, 0.06, 0.01])
    assert stats.reference_age(laps, med, trim, tol=0.05, fit_start=6) == 5
    assert stats.reference_age(laps, med, trim, tol=0.07, fit_start=6) == 3
    assert stats.reference_age(laps, med + 0.5, trim + 0.5, tol=0.05, fit_start=6) == 6


def test_pooled_edition_variance_recovers_components():
    rng = np.random.default_rng(4)
    n, tau, sig_ed, se = 4000, 0.02, 0.01, 0.005
    theta = rng.normal(0.06, tau, n)
    xa = theta + rng.normal(0, sig_ed, n) + rng.normal(0, se, n)
    xb = theta + 0.01 + rng.normal(0, sig_ed, n) + rng.normal(0, se, n)  # season shift
    tau2, s2 = stats.pooled_edition_variance(xa, xb, np.full(n, se**2), np.full(n, se**2))
    assert tau2 == pytest.approx(tau**2, rel=0.15)
    assert s2 == pytest.approx(sig_ed**2, rel=0.15)


def test_pooled_edition_variance_clips_at_zero():
    xa = np.array([0.05, 0.06, 0.07])
    xb = np.array([0.07, 0.06, 0.05])  # negative covariance
    tau2, s2 = stats.pooled_edition_variance(xa, xb, np.ones(3), np.ones(3))
    assert tau2 == 0.0 and s2 == 0.0


def test_eb_weight():
    assert stats.eb_weight(0.0, 1.0, 1.0, 3) == 0.0
    assert stats.eb_weight(1.0, 0.0, 0.0, 1) == 1.0
    assert stats.eb_weight(1.0, 1.0, 1.0, 1) == pytest.approx(1 / 3)
    assert stats.eb_weight(1.0, 1.0, 1.0, 2) == pytest.approx(0.5)


def test_lag1_autocorr_only_uses_consecutive_pairs_within_groups():
    rng = np.random.default_rng(5)
    n = 20_000
    e = np.empty(n)
    e[0] = rng.normal()
    for i in range(1, n):
        e[i] = 0.6 * e[i - 1] + rng.normal()
    group = np.repeat(np.arange(n // 50), 50)
    index = np.tile(np.arange(50), n // 50)
    assert stats.lag1_autocorr(group, index, e) == pytest.approx(0.6, abs=0.03)
    shuffled_index = index.copy()
    shuffled_index[::2] += 1000  # no consecutive pairs left
    assert np.isnan(stats.lag1_autocorr(group, shuffled_index, e))


def test_bands():
    assert stats.age_band(np.array([3, 7, 8, 12, 13]), start=3, width=5).tolist() == [0, 0, 1, 1, 2]
    assert stats.phase_band(np.array([1, 19, 20, 40, 57]), np.full(5, 57), n=3).tolist() == [
        0,
        0,
        1,
        2,
        2,
    ]


def test_cell_support_counts_distinct_stints_and_races():
    keys = (np.array(["C2", "C2", "C2", "C3"]), np.array([0, 0, 0, 0]))
    stint = np.array([1, 1, 2, 3])
    race = np.array([10, 10, 11, 10])
    cells = stats.cell_support(keys, stint, race)
    assert cells[("C2", 0)] == (2, 2)
    assert cells[("C3", 0)] == (1, 1)


def test_cluster_bootstrap_is_reproducible_and_resamples_clusters():
    values = np.array([1.0, 1.0, 5.0, 5.0])
    clusters = np.array([0, 0, 1, 1])
    a = stats.cluster_bootstrap(lambda idx: values[idx].mean(), clusters, 200, seed=7)
    b = stats.cluster_bootstrap(lambda idx: values[idx].mean(), clusters, 200, seed=7)
    assert np.array_equal(a, b)
    assert set(np.unique(a)) <= {1.0, 3.0, 5.0}


def test_variance_share_recovers_between_group_component():
    from f1_strategy.analysis.eda import variance_share

    rng = np.random.default_rng(8)
    g = np.repeat(np.arange(300), 10)
    x = np.repeat(rng.normal(0, 1.0, 300), 10) + rng.normal(0, 2.0, 3000)
    out = variance_share(g, x)
    assert out["between_var"] == pytest.approx(1.0, rel=0.25)
    assert out["within_var"] == pytest.approx(4.0, rel=0.1)
    assert out["share"] == pytest.approx(0.2, abs=0.05)


def test_binned_means_assigns_half_open_bins():
    from f1_strategy.analysis.eda import binned_means

    x = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    y = np.array([1.0, 1.0, 3.0, 3.0, 9.0, 9.0])
    cl = np.array([0, 1, 0, 1, 0, 1])
    out = binned_means(x, y, [0, 1, 2], cl, n_boot=50)
    assert out["mean"].tolist() == [1.0, 3.0]
    assert out["n"].tolist() == [2, 2]
