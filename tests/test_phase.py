from dataclasses import replace

import numpy as np
import pytest

from f1_strategy.synthetic.generator import SyntheticConfig, generate_laps
from f1_strategy.synthetic.phase import false_positive_rate, fit_phase_model

CFG = SyntheticConfig(n_races=20, noise_sd=0.1)


def test_no_interaction_gives_gamma_near_zero():
    data = generate_laps(CFG)
    fit = fit_phase_model(data, CFG.compounds, CFG.reference_age, CFG.race_laps)
    assert np.all(np.abs(fit["gamma"]) < 4 * fit["se"])
    assert fit["g"] == pytest.approx(CFG.common_trend_gain, abs=0.01)


def test_injected_interaction_is_recovered():
    data = generate_laps(CFG)
    u = data.tyre_age - CFG.reference_age
    lc = data.lap - CFG.race_laps / 2
    gamma = np.array([0.0, 5e-4, 1e-3])
    idx = np.searchsorted(np.array(CFG.compounds), data.compound)
    data = replace(data, lap_time=data.lap_time + gamma[idx] * u * lc)
    fit = fit_phase_model(data, CFG.compounds, CFG.reference_age, CFG.race_laps)
    assert fit["gamma"] == pytest.approx(gamma, abs=3 * fit["se"].max())


def test_assumed_curvature_is_removed_before_fitting():
    cfg = replace(CFG, trend_curvature=2e-4)
    data = generate_laps(cfg)
    right = fit_phase_model(data, cfg.compounds, cfg.reference_age, cfg.race_laps, 2e-4)
    wrong = fit_phase_model(data, cfg.compounds, cfg.reference_age, cfg.race_laps, 0.0)
    assert np.all(np.abs(right["gamma"]) < 4 * right["se"])
    assert np.max(np.abs(wrong["gamma"] / wrong["se"])) > 4


def test_false_positive_rate_is_reproducible():
    a = false_positive_rate(CFG, 0.0, n_seeds=5)
    b = false_positive_rate(CFG, 0.0, n_seeds=5)
    assert a == b
    assert 0 <= a["rate"] <= 1 and a["tests"] == 5 * len(CFG.compounds)
