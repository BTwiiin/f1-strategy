"""M6-S4 D9 verdict engine (D9, D19, D22-D25, D45) on constructed figures and synthetic errors."""

import numpy as np
import pytest

from f1_strategy import m6_verdict
from f1_strategy.forecast import metrics

S = m6_verdict.VerdictSettings(
    floor=0.0230,
    primary_horizon=10,
    sign_horizon=10,
    noninferiority_horizons=(5, 15),
    min_race_share=0.60,
    ci_level=0.90,
    margin=0.01,
    power=0.80,
    n_boot=200,
    seed=0,
    first_half=(1, 12),
    second_half=(13, 24),
    zero_is_same_sign=False,
)


def _p(est, lower, upper, sd=0.01):
    return {"estimate": est, "lower": lower, "upper": upper, "sd": sd}


def _fig(**over):
    """Passing figures: differences are MAE(complex) - MAE(simpler), negative = gain."""
    fig = {
        "paired": {
            5: _p(0.0, -0.01, 0.005),
            10: _p(-0.05, -0.07, -0.03),
            15: _p(0.0, -0.01, 0.005),
        },
        "halves": {"first": -0.04, "second": -0.06},
        "races": {r: -0.05 for r in range(10)},
        "label": m6_verdict.UNDERPOWERED,
    }
    for k, v in over.items():
        fig[k] = {**fig[k], **v} if isinstance(v, dict) and k != "races" else v
    return fig


def test_from_config_reads_the_locked_settings():
    s = m6_verdict.VerdictSettings.from_config()
    assert s.floor == m6_verdict.D23_FLOOR_S == 0.0230
    assert (s.primary_horizon, s.sign_horizon, s.noninferiority_horizons) == (10, 10, (5, 15))
    assert (s.first_half, s.second_half) == ((1, 12), (13, 24))
    assert (s.min_race_share, s.ci_level, s.margin, s.power) == (0.60, 0.90, 0.01, 0.80)
    assert (s.n_boot, s.seed, s.zero_is_same_sign) == (1000, 0, False)


def test_all_conditions_pass_keeps():
    out = m6_verdict.decide(_fig(), S)
    assert out["verdict"] == "keep" and out["reasons"] == []
    assert out["gain"] == 0.05 and out["label"] == "underpowered (D19)"


@pytest.mark.parametrize(
    ("over", "code"),
    [
        ({"paired": {10: _p(-0.02, -0.03, -0.01)}}, "GAIN_BELOW_FLOOR"),
        ({"paired": {10: _p(-0.05, -0.12, 0.02)}}, "CI_INCLUDES_ZERO"),
        ({"halves": {"second": 0.01}}, "HALF_SIGN"),
        ({"halves": {"first": 0.0}}, "HALF_SIGN"),  # a zero half is not the same sign
        ({"halves": {"second": None}}, "HALF_SIGN"),  # a half without targets
        ({"races": {r: -0.05 if r < 5 else 0.05 for r in range(10)}}, "RACE_SHARE"),
        ({"paired": {5: _p(0.0, -0.01, 0.011)}}, "NI_H5"),
        ({"paired": {15: _p(0.0, -0.01, 0.011)}}, "NI_H15"),
    ],
)
def test_each_condition_fails_on_its_own(over, code):
    out = m6_verdict.decide(_fig(**over), S)
    assert out["verdict"] == "drop" and out["reasons"] == [code]


def test_reasons_list_every_failing_condition():
    fig = _fig(paired={10: _p(-0.01, -0.05, 0.03), 5: _p(0.0, 0.0, 0.02)})
    assert m6_verdict.decide(fig, S)["reasons"] == ["GAIN_BELOW_FLOOR", "CI_INCLUDES_ZERO", "NI_H5"]


def test_zero_races_count_against_the_share():
    # 5 gains and 5 exact zeros: share 0.5 (excluding zeros would give 1.0)
    out = m6_verdict.decide(_fig(races={r: -0.05 if r < 5 else 0.0 for r in range(10)}), S)
    assert out["race_share_same_sign"] == 0.5 and out["reasons"] == ["RACE_SHARE"]


def test_boundaries():
    # gain == floor, share == 0.60, NI upper == margin: all pass
    fig = _fig(
        paired={10: _p(-0.0230, -0.04, -0.01), 5: _p(0.0, -0.01, 0.01), 15: _p(0.0, -0.01, 0.01)},
        races={r: -0.05 if r < 6 else 0.0 for r in range(10)},
    )
    out = m6_verdict.decide(fig, S)
    assert out["race_share_same_sign"] == 0.6
    assert out["verdict"] == "keep", out["reasons"]
    # an interval bound exactly at 0 does not exclude 0
    for p in (_p(-0.05, -0.1, 0.0), _p(0.05, 0.0, 0.1)):
        assert "CI_INCLUDES_ZERO" in m6_verdict.decide(_fig(paired={10: p}), S)["reasons"]


def test_floor_is_an_argument():
    s = m6_verdict.VerdictSettings(**{**S.__dict__, "floor": 0.06})
    assert m6_verdict.decide(_fig(), s)["reasons"] == ["GAIN_BELOW_FLOOR"]


def test_mde_known_answers():
    # N2: MDE = max(floor, 1.645 SD) + 0.842 SD, with exact z values
    sd = {5: 0.02, 10: 0.023, 15: 0.02}
    d = m6_verdict.power_figures(sd, S)
    assert d["mde"] == pytest.approx(0.05718892, abs=1e-8) and not d["floor_binding"]
    d = m6_verdict.power_figures({5: 0.02, 10: 0.01, 15: 0.02}, S)
    assert d["mde"] == pytest.approx(0.0230 + 0.84162123 * 0.01, abs=1e-8) and d["floor_binding"]


def test_ni_pass_probability_known_answers():
    z = metrics.interval_z(0.90)
    d = m6_verdict.power_figures({5: 0.023, 10: 0.02, 15: 0.01 / z}, S)
    assert d["ni_pass_probability"][5] == pytest.approx(0.11312582, abs=1e-8)
    assert d["ni_pass_probability"][15] == pytest.approx(0.5, abs=1e-12)


def _synthetic(seed=1, gain=0.05):
    """20 races in rounds 1..20, 6 origins x 15 stint laps each; the complex model is better by
    about ``gain`` on every lap, with noise."""
    rng = np.random.default_rng(seed)
    race = np.repeat(np.arange(100, 120), 90)
    round_ = race - 99
    stint_lap = np.tile(np.arange(1, 16), 120)
    simpler = np.abs(rng.normal(0, 0.8, race.size))
    complex_ = np.abs(simpler - gain + rng.normal(0, 0.05, race.size))
    return complex_, simpler, race, stint_lap, round_


def test_figures_reproduce_paired_mae_difference():
    c, b, race, sl, rnd = _synthetic()
    fig = m6_verdict.figures(c, b, race, sl, rnd, S)
    for h in (5, 10, 15):
        m = sl <= h
        ref = metrics.paired_mae_difference(c[m], b[m], race[m], S.n_boot, S.seed, S.ci_level)
        assert fig["paired"][h] == ref
    assert fig["d45"]["sd"] == {h: fig["paired"][h]["sd"] for h in (5, 10, 15)}
    sd_ni = {h: fig["paired"][h]["sd"] for h in (5, 15)}
    assert fig["noninferiority_check"] == metrics.noninferiority_check(sd_ni, 0.01, 0.90, 0.80)
    assert fig["label"] == "underpowered (D19)"


def test_figures_stability_inputs():
    c, b, race, sl, rnd = _synthetic()
    c[race == 105] = b[race == 105]  # an exact zero race
    keep = ~((race == 106) & (sl <= 10))  # a race without h = 10 targets
    c, b, race, sl, rnd = (a[keep] for a in (c, b, race, sl, rnd))
    fig = m6_verdict.figures(c, b, race, sl, rnd, S)
    assert 106 not in fig["races"] and fig["races"][105] == 0.0 and len(fig["races"]) == 19
    m = (sl <= 10) & (rnd <= 12)
    assert fig["halves"]["first"] == pytest.approx(np.mean(c[m] - b[m]), abs=1e-15)
    out = m6_verdict.decide(fig, S)
    assert out["race_same_sign"][105] is False


def test_figures_end_to_end_keep_and_drop():
    fig = m6_verdict.figures(*_synthetic(gain=0.05), S)
    assert m6_verdict.decide(fig, S)["verdict"] == "keep"
    fig = m6_verdict.figures(*_synthetic(gain=0.0), S)
    assert m6_verdict.decide(fig, S)["verdict"] == "drop"


def test_figures_rejects_rounds_outside_the_halves():
    c, b, race, sl, rnd = _synthetic()
    with pytest.raises(ValueError, match="D22 half"):
        m6_verdict.figures(c, b, race, sl, rnd + 10, S)
