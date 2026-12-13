"""In-stint forecast: the forecast-side formulas, and the weights fixed in config are those of
the 2023 estimate (no 2024 data is read)."""

import pytest
from test_dev_data import _has_m3

from f1_strategy import config, season_instint
from f1_strategy.forecast import instint

LAPS = [(2, 100.0), (3, 99.0), (4, 98.0), (5, 97.0)]


def test_naive_is_the_mean_of_the_last_laps():
    assert instint.naive(LAPS, 3) == 98.0


def test_mean_residual_is_observed_minus_b2():
    b2 = {2: 99.0, 3: 99.0, 4: 99.0, 5: 99.0}
    assert instint.mean_residual(LAPS, b2) == pytest.approx((1 + 0 - 1 - 2) / 4)


@pytest.mark.skipif(not _has_m3(), reason="development database with M3 tables not built")
def test_weights_are_the_2023_estimate():
    """The weight sample is 2023 only, and w_k and n in config are its estimate exactly."""
    cfg = instint.InStintConfig.from_config()
    assert cfg.weight_season == 2023
    c = config.load("model")["instint"]
    for k in (cfg.k, *cfg.k_descriptive):
        w, n = season_instint.weight(k)
        assert (w, n) == (cfg.weights[k], c[f"w{k}_n"])
        assert 0 <= w <= 1
