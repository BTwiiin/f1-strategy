"""Forecast metrics (M5; D17, D19): constructed cases with known answers."""

import numpy as np
import pytest

from f1_strategy.forecast import metrics

# Two races, three origins. Rows are target laps (stint laps 2..).
RACE = np.array([1, 1, 1, 1, 2, 2, 2, 2, 2, 2])
ORIGIN = np.array([10, 10, 10, 11, 20, 20, 20, 20, 20, 20])
LAP = np.array([2, 3, 6, 2, 2, 3, 4, 5, 6, 12])
ERR = np.array([1.0, -1.0, 2.0, 0.5, -0.5, 0.5, 1.0, -1.0, 3.0, 4.0])


def test_pooled_mae_and_rmse_use_targets_up_to_h():
    mae, rmse, n = metrics.pooled(ERR, LAP, h=5)
    sel = np.abs(ERR[LAP <= 5])
    assert n == 7
    assert mae == pytest.approx(sel.mean())
    assert rmse == pytest.approx(np.sqrt(np.mean(ERR[LAP <= 5] ** 2)))


def test_pooled_ignores_nan_errors_not_in_the_scored_set():
    err = ERR.copy()
    err[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        metrics.pooled(err, LAP, h=5)


def test_by_stint_lap():
    out = metrics.by_stint_lap(ERR, LAP, max_stint_lap=6)
    assert out["stint_lap"].tolist() == [2, 3, 4, 5, 6]
    assert out["n"].tolist() == [3, 2, 1, 1, 2]
    assert out["mae"][0] == pytest.approx(np.mean([1.0, 0.5, 0.5]))


def test_origin_weighted_mae_averages_per_origin_maes():
    got = metrics.origin_weighted_mae(ERR, ORIGIN, LAP, h=5)
    per_origin = [np.mean([1.0, 1.0]), 0.5, np.mean([0.5, 0.5, 1.0, 1.0])]
    assert got == pytest.approx(np.mean(per_origin))
    # Long stints dominate the pooled MAE but not the origin-weighted one.
    assert metrics.pooled(ERR, LAP, h=15)[0] != pytest.approx(
        metrics.origin_weighted_mae(ERR, ORIGIN, LAP, h=15)
    )


def test_post_stop_error_uses_the_first_clean_targets():
    pred = np.array([1.0, 2.0, 3.0, 9.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    obs = np.zeros(10)
    out = metrics.post_stop_error(pred, obs, ORIGIN, LAP, n_laps=3, min_laps=2, max_stint_lap=15)
    # Origin 10: first three targets (laps 2, 3, 6) -> mean(1, 2, 3) = 2. Origin 11 has one
    # target (< 2) and is skipped. Origin 20: laps 2, 3, 4 -> 1.
    assert dict(zip(out["origin"].tolist(), out["error"].tolist(), strict=True)) == {
        10: 2.0,
        20: 1.0,
    }


def test_post_stop_error_only_uses_targets_at_the_start_of_the_stint():
    """Window at stint lap 6: origin 10 keeps laps 2, 3, 6 and origin 20 laps 2, 3, 4. At 3,
    both keep laps 2-3. A target beyond the window never counts."""
    pred = np.array([1.0, 2.0, 3.0, 9.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    obs = np.zeros(10)
    at6 = metrics.post_stop_error(pred, obs, ORIGIN, LAP, n_laps=3, min_laps=2, max_stint_lap=6)
    assert at6["error"].tolist() == [2.0, 2.0]
    at3 = metrics.post_stop_error(pred, obs, ORIGIN, LAP, n_laps=3, min_laps=2, max_stint_lap=3)
    assert at3["error"].tolist() == [1.5, 1.5]
    late = np.array([7, 8, 9])
    out = metrics.post_stop_error(np.ones(3), np.zeros(3), np.ones(3), late, 3, 2, max_stint_lap=6)
    assert out["origin"].size == 0


def test_degradation_error_is_zero_for_the_true_degradation_and_trend():
    """Synthetic races: forecasts from the true parameters (true d_c and true g, i.e. the
    noise-free lap times) have zero slope error on average, because forecast and observed
    slopes are both net slopes. Dropping the trend from the forecast shows up as +g."""
    from dataclasses import replace

    from f1_strategy.synthetic.generator import SyntheticConfig, generate_laps

    cfg = SyntheticConfig(n_races=20, noise_sd=0.15)
    obs = generate_laps(cfg)
    true = generate_laps(replace(cfg, noise_sd=0.0))  # same plans and offsets, no noise
    clean = (obs.lap > 1) & ~obs.is_in_lap & ~obs.is_out_lap
    stint_lap = obs.tyre_age  # new sets: tyre age = stint lap
    args = (obs.stint_id[clean], stint_lap[clean])
    exact = metrics.degradation_error(true.lap_time[clean], true.lap_time[clean], *args, min_laps=5)
    assert np.abs(exact["error"]).max() < 1e-9
    noisy = metrics.degradation_error(true.lap_time[clean], obs.lap_time[clean], *args, min_laps=5)
    se = noisy["error"].std(ddof=1) / np.sqrt(noisy["error"].size)
    assert abs(noisy["error"].mean()) < 3 * se and noisy["error"].size > 500
    no_trend = true.lap_time + cfg.common_trend_gain * (true.lap - 1)
    shifted = metrics.degradation_error(no_trend[clean], true.lap_time[clean], *args, min_laps=5)
    assert shifted["error"] == pytest.approx(cfg.common_trend_gain)


def test_degradation_error_compares_slopes_over_the_same_targets():
    lap = np.array([2, 3, 4, 5, 6, 2, 3])
    origin = np.array([1, 1, 1, 1, 1, 2, 2])
    obs = 80 + 0.10 * lap
    pred = 80 + 0.05 * lap
    out = metrics.degradation_error(pred, obs, origin, lap, min_laps=5)
    assert out["origin"].tolist() == [1]  # origin 2 has too few targets
    assert out["error"][0] == pytest.approx(-0.05)


def test_degradation_error_requires_the_lap_span():
    lap = np.array([2, 3, 4, 5, 6])  # five targets spanning 5 stint laps (2..6): enough
    assert metrics.degradation_error(lap * 1.0, lap * 1.0, np.ones(5), lap, 5)["origin"].size == 1
    lap = np.array([2, 2, 3, 4, 5])  # five rows but only 4 distinct laps spanning 2..5
    assert metrics.degradation_error(lap * 1.0, lap * 1.0, np.ones(5), lap, 5)["origin"].size == 0


def test_common_set_is_the_intersection_of_forecasts():
    a = np.array([1.0, np.nan, 3.0, 4.0])
    b = np.array([1.0, 2.0, np.nan, 4.0])
    assert metrics.common_set(a, b).tolist() == [True, False, False, True]


def test_censoring_diagnostic_splits_by_end_type_and_reach():
    end = np.array(["pit_green"] * 4 + ["race_end"] * 6)
    reached = np.array([True, True, True, False] + [True] * 6)
    rows = metrics.censoring_diagnostic(ERR, ORIGIN, LAP, end, reached, h=10, window=5)
    by = {(r["end_type"], r["reached"]): r for r in rows}
    assert by[("pit_green", True)]["origins"] == 1 and by[("pit_green", False)]["origins"] == 1
    assert by[("pit_green", True)]["mae_h"] == pytest.approx(np.mean([1.0, 1.0, 2.0]))
    assert by[("pit_green", True)]["mae_window"] == pytest.approx(1.0)
    assert by[("race_end", True)]["laps_h"] == 5  # lap 12 is beyond h = 10


def test_race_cluster_interval_is_the_normal_approximation():
    est, lo, hi, sd = metrics.race_cluster_mae(np.abs(ERR), RACE, n_boot=500, seed=0)
    assert est == pytest.approx(np.abs(ERR).mean())
    assert sd > 0
    assert (lo, hi) == pytest.approx((est - 1.6448536 * sd, est + 1.6448536 * sd))
    again = metrics.race_cluster_mae(np.abs(ERR), RACE, n_boot=500, seed=0)
    assert again == (est, lo, hi, sd)


def test_paired_difference_is_exact_when_models_differ_by_a_constant():
    a = np.abs(ERR)
    b = a + 0.2
    diff = metrics.paired_mae_difference(a, b, RACE, n_boot=200, seed=1)
    assert diff["estimate"] == pytest.approx(-0.2)  # MAE(a) - MAE(b): a is better
    assert diff["sd"] == pytest.approx(0.0, abs=1e-12)
    assert diff["lower"] == pytest.approx(-0.2) and diff["upper"] == pytest.approx(-0.2)


def test_interval_z():
    assert metrics.interval_z(0.90) == pytest.approx(1.6448536)
    assert metrics.interval_z(0.95) == pytest.approx(1.9599640)


def test_noninferiority_check_is_powered_only_when_z_times_sd_fits_the_margin():
    ok = metrics.noninferiority_check({5: 0.002, 15: 0.004}, margin=0.01, level=0.9, power=0.8)
    assert ok["z"] == pytest.approx(1.6448536 + 0.8416212)  # 2.4865; 2.4865 * 0.004 = 0.00995
    assert ok["powered"] and ok["label"] == ""
    weak = metrics.noninferiority_check({5: 0.002, 15: 0.0041}, margin=0.01, level=0.9, power=0.8)
    assert not weak["powered"] and weak["label"] == "underpowered"
    assert weak["margin"] == 0.01  # never widened (D19)
    assert weak["max_sd"] == pytest.approx(0.0041)


def test_power_factor_matches_the_interval_definition():
    """Zero true deterioration with an SD at which the check is exactly powered: the upper
    D19 bound lies within the margin in 80 % of simulated estimates."""
    rng = np.random.default_rng(3)
    margin, level = 0.01, 0.9
    sd = margin / (metrics.interval_z(level) + 0.8416212)
    est = rng.normal(0.0, sd, 200_000)
    assert np.mean(est + metrics.interval_z(level) * sd <= margin) == pytest.approx(0.8, abs=0.005)


def test_metrics_config_reads_the_pre_registered_values():
    cfg = metrics.MetricsConfig.from_config()
    assert cfg.horizons == (5, 10, 15) and cfg.noninferiority_horizons == (5, 15)
    assert cfg.noninferiority_margin == 0.01 and cfg.noninferiority_power == 0.8
    assert cfg.ci_level == 0.9 and (cfg.bootstrap_samples, cfg.bootstrap_seed) == (1000, 0)
    assert (cfg.post_stop_laps, cfg.post_stop_min_laps, cfg.post_stop_max_stint_lap) == (3, 2, 6)
    assert cfg.slope_min_laps == 5
