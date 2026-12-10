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
    assert evaluation["walk_forward"] == {"window": "expanding"}
    assert evaluation["feasibility_gate"] == {"eligibility_min_green_flag_lap_share": 0.80}
    ct = model["common_trend"]
    assert (ct["fuel_gain_min"], ct["fuel_gain_max"], ct["fuel_gain_median"]) == (
        0.029,
        0.082,
        0.056,
    )


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("splits", "development_seasons", [2024, 2025], "disjoint"),
        ("splits", "burn_in_seasons", [2026], "must follow"),
        (
            "feasibility_gate",
            "eligibility_min_green_flag_lap_share",
            1.5,
            "eligibility_min_green_flag_lap_share",
        ),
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
        ("fuel_gain_median", 0.09, "fuel_gain_median"),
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
    ],
)
def test_validate_rejects_invalid_m5_model(evaluation, model, section, key, value, message):
    bad = copy.deepcopy(model)
    bad[section][key] = value
    with pytest.raises(ValueError, match=message):
        config.validate(evaluation, bad)


def test_m6_model_spec_values(evaluation, model):
    """M6 pre-registration (D30-D38 in modelling_plan.md): GAM values as decided."""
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
