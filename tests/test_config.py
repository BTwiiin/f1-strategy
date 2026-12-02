import copy

import pytest

from f1_strategy import config


@pytest.fixture
def evaluation():
    return config.load("evaluation")


@pytest.fixture
def model():
    return config.load("model")


def test_committed_config_is_valid(evaluation, model):
    config.validate(evaluation, model)


def test_event_defaults_load():
    assert config.load("events/default")["tyre_rules"]["min_distinct_dry_compounds"] == 2


def test_common_trend_grid(model):
    ct = model["common_trend"]
    grid = config.common_trend_grid(ct)
    assert grid == [round(0.01 * i, 10) for i in range(12)]  # 0.00 ... 0.11 s/lap
    assert grid[0] <= ct["fuel_gain_min"] - ct["track_evolution_allowance"]
    assert grid[-1] >= ct["fuel_gain_max"] + ct["track_evolution_allowance"]
    assert ct["central_scenario"] in grid


def test_resolution_grid_spans_same_range(model):
    ct = model["common_trend"]
    fine = config.common_trend_grid(ct, ct["dev_resolution_step"])
    assert len(fine) == 23
    assert (fine[0], fine[-1]) == (0.0, 0.11)
    assert set(config.common_trend_grid(ct)) <= set(fine)


def test_grid_rejects_step_not_dividing_range(model):
    with pytest.raises(ValueError, match="does not divide"):
        config.common_trend_grid(model["common_trend"], 0.03)


def test_fixed_m0_values(evaluation, model):
    """Values frozen at M0. A failure here is a contract change, not a routine edit."""
    assert evaluation["splits"] == {
        "burn_in_seasons": [2023],
        "development_seasons": [2024],
        "holdout_seasons": [2025],
    }
    assert evaluation["walk_forward"] == {"window": "expanding", "prediction_cutoff": "race_start"}
    assert evaluation["feasibility_gate"] == {
        "eligibility_min_green_flag_lap_share": 0.80,
        "support_min_stints_per_age": 10,
        "support_min_races_per_age": 3,
        "support_min_circuit_races": 1,
        "scenario": "central",
        "regret_quantile": 0.90,
        "tau_gate_s": 5.0,
        "min_decision_useful_share": 0.50,
        "required_supported_plan_classes": ["one_stop", "two_stop"],
    }
    assert evaluation["decision_rule"]["comparison_set"] == "supported"
    ct = model["common_trend"]
    assert (ct["fuel_gain_min"], ct["fuel_gain_max"], ct["fuel_gain_median"]) == (
        0.029,
        0.082,
        0.056,
    )
    assert ct["central_scenario"] == 0.06


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("splits", "development_seasons", [2024, 2025], "disjoint"),
        ("splits", "burn_in_seasons", [2026], "must follow"),
        ("feasibility_gate", "regret_quantile", 1.0, "regret_quantile"),
        ("decision_rule", "regret_quantile", 0.0, "regret_quantile"),
        ("feasibility_gate", "min_decision_useful_share", 0.0, "min_decision_useful_share"),
        (
            "feasibility_gate",
            "eligibility_min_green_flag_lap_share",
            1.5,
            "eligibility_min_green_flag_lap_share",
        ),
        ("feasibility_gate", "support_min_stints_per_age", 0, "support_min_stints_per_age"),
        ("feasibility_gate", "support_min_races_per_age", 2.5, "support_min_races_per_age"),
    ],
)
def test_validate_rejects_invalid_evaluation(evaluation, model, section, key, value, message):
    bad = copy.deepcopy(evaluation)
    bad[section][key] = value
    with pytest.raises(ValueError, match=message):
        config.validate(bad, model)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("central_scenario", 0.05, "central_scenario"),
        ("fuel_gain_median", 0.09, "fuel_gain_median"),
        ("dev_resolution_step", 0.003, "does not divide"),
    ],
)
def test_validate_rejects_invalid_common_trend(evaluation, model, key, value, message):
    bad = copy.deepcopy(model)
    bad["common_trend"][key] = value
    with pytest.raises(ValueError, match=message):
        config.validate(evaluation, bad)


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("ablation", "noninferiority_margin_s", 0.0, "noninferiority_margin_s"),
        ("ablation", "noninferiority_power", 1.0, "noninferiority_power"),
        ("ablation", "ci_level", 0.0, "ci_level"),
        ("metrics", "post_stop_max_stint_lap", 3, "post_stop_max_stint_lap"),
        ("metrics", "post_stop_max_stint_lap", 16, "post_stop_max_stint_lap"),
        ("ablation", "noninferiority_horizons", [5, 20], "noninferiority_horizons"),
        ("metrics", "post_stop_min_laps", 4, "post_stop_min_laps"),
        ("metrics", "slope_min_laps", 1, "slope_min_laps"),
        ("metrics", "censoring_common_window", 16, "censoring_common_window"),
        ("metrics", "bootstrap_samples", 0, "bootstrap_samples"),
    ],
)
def test_validate_rejects_invalid_m5_evaluation(evaluation, model, section, key, value, message):
    bad = copy.deepcopy(evaluation)
    bad[section][key] = value
    with pytest.raises(ValueError, match=message):
        config.validate(bad, model)


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("b2", "min_mu_laps", 0, "min_mu_laps"),
        ("pit_loss", "min_reference_laps", 4, "min_reference_laps"),
        ("pit_loss", "min_stops_for_error", 0, "min_stops_for_error"),
        ("b1", "min_stints_per_cell", 0, "min_stints_per_cell"),
        ("b1", "min_races_per_cell", 11, "min_races_per_cell"),
        ("race_update", "min_drivers", 0, "min_drivers"),
        ("race_update", "min_tau2_races", 1, "min_tau2_races"),
        ("race_update", "bootstrap_samples", 1, "bootstrap_samples"),
        ("e1", "seeds", 1, "seeds"),
        ("e1", "parameter_tolerance_sd", 0.0, "parameter_tolerance_sd"),
        ("e1", "max_mae_ratio", 0.9, "max_mae_ratio"),
        ("e1", "noise_df", 2.0, "noise_df"),
        ("e1", "noise_ar1", 1.0, "noise_ar1"),
        ("e1", "n_races", 20, "n_races"),
        ("e1", "history_races", 0, "history_races"),
        ("e1", "noise_sd", 0.0, "noise_sd"),
        ("pit_loss_check", "seeds", 1, "seeds"),
        ("pit_loss_check", "max_abs_bias_s", 0.0, "max_abs_bias_s"),
        ("race_update_check", "seeds", 1, "seeds"),
        ("race_update_check", "n_races", 20, "n_races"),
        ("race_update_check", "race_trend_sd", 0.0, "race_trend_sd"),
        ("race_update_check", "max_mae_ratio_shifted", 0.0, "max_mae_ratio_shifted"),
    ],
)
def test_validate_rejects_invalid_m5_model(evaluation, model, section, key, value, message):
    bad = copy.deepcopy(model)
    bad[section][key] = value
    with pytest.raises(ValueError, match=message):
        config.validate(evaluation, bad)


def test_m6_verdict_rule_values(evaluation):
    """M6 pre-registration (D22, D28 in modelling_plan.md): values as decided."""
    assert evaluation["d9"] == {
        "first_half_rounds": [1, 12],
        "second_half_rounds": [13, 24],
        "sign_horizon": 10,
        "zero_is_same_sign": False,
    }
    assert evaluation["diagnostics"] == {
        "top_k": 10,
        "robust_z_scale": 1.4826,
        "b2_lap_error_threshold_s": 5.0,
        "max_stint_lap": 15,
    }


def test_m6_model_spec_values(evaluation, model):
    """M6 pre-registration (D30-D38 in modelling_plan.md): values as decided."""
    gam = model["gam"]
    assert (gam["age_constraint"], gam["lap_trend_constraint"]) == (
        "zero_at_reference_age",
        "sum_to_zero",
    )
    assert (gam["gcv_order"], gam["gcv_sweeps"], gam["extrapolation"]) == (
        "age_by_ccode_then_lap",
        2,
        "linear_boundary_slope",
    )
    gbm = model["gbm"]
    assert {k: gbm[k] for k in (
        "target", "cv_folds", "fold_scheme", "objective", "huber_alpha_scale", "seed",
        "deterministic", "num_threads", "min_training_rows", "min_early_stopping_races",
    )} == {
        "target": "cross_fitted_b2_residual", "cv_folds": 5, "fold_scheme": "contiguous_races",
        "objective": "huber", "huber_alpha_scale": 1.345, "seed": 0, "deterministic": True,
        "num_threads": 1, "min_training_rows": 2000, "min_early_stopping_races": 2,
    }  # fmt: skip
    f = model["features"]
    assert {k: f[k] for k in (
        "f3_gate_season", "f3_gate_bootstrap_quantile", "f3_gate_bootstrap_samples",
        "f3_gate_seed", "f4_temperature_change_min", "f5_position_change_laps",
    )} == {
        "f3_gate_season": 2023, "f3_gate_bootstrap_quantile": 0.05,
        "f3_gate_bootstrap_samples": 1000, "f3_gate_seed": 0,
        "f4_temperature_change_min": 15, "f5_position_change_laps": 5,
    }  # fmt: skip
    assert model["gam_check"] == {
        "seeds": 20, "slow_test_seeds": 3, "n_races": 41, "history_races": 20,
        "noise_sd": 0.39, "parameter_tolerance_sd": 3.0, "max_mae_ratio_correct": 1.01,
        "cliff_age": 10, "cliff_slope": 0.5,
    }  # fmt: skip
    assert model["gbm_check"] == {
        "seeds": 10, "slow_test_seeds": 3, "n_races": 41, "history_races": 20,
        "noise_sd": 0.39, "max_mae_ratio_null": 1.01, "n_teams": 10,
        "team_degradation_sd": 0.02, "team_pattern_seed": 10000, "min_oracle_gain_share": 0.50,
    }  # fmt: skip
    assert evaluation["conformal"] == {
        "score": "signed_error", "upper_index": "ceil", "lower_index": "floor",
        "coverage_levels": [0.50, 0.90], "min_source_history_races": 10,
    }  # fmt: skip


def test_m6_gam_cliff_is_scored_and_observable(model):
    """N5: the check's cliff lies inside the ages reached at stint laps <= max_stint_lap on a
    new set and below every censoring age of the generator."""
    from f1_strategy.synthetic.generator import SyntheticConfig

    cliff = model["gam_check"]["cliff_age"]
    assert cliff <= config.load("evaluation")["forecast"]["max_stint_lap"]
    assert cliff < min(SyntheticConfig().censoring_age)
