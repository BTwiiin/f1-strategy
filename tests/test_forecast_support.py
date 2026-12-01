"""Support per training window and the prior for unsupported compounds (M5: B1, support
and prior) on synthetic data, including L9 (the prior uses only nominations and history)
and B2's use of the prior."""

from dataclasses import replace

import numpy as np
import pytest

from f1_strategy.forecast import harness, support
from f1_strategy.forecast.b2 import B2, B2Config, race_parameters
from f1_strategy.forecast.origins import OriginConfig
from f1_strategy.simulation.support import SupportThresholds
from f1_strategy.synthetic import adapter
from f1_strategy.synthetic.generator import SyntheticConfig, generate_laps

TH = SupportThresholds(
    min_stints_per_age=10, min_races_per_age=3, min_circuit_races=1, extrapolation_margin_laps=3
)
CFG = B2Config(reference_age=6, huber_k=1.345, first_training_race_lap=6, support=TH)
ORIGIN_CFG = OriginConfig(
    min_clean_laps_before_origin=3, first_training_race_lap=6, min_mu_laps=3, max_stint_lap=15
)


def test_profile_counts_distinct_stints_and_races():
    comp = np.array(["C2", "C2", "C2", "C3"])
    age = np.array([6, 6, 7, 6])
    stint = [(1, 1, 1), (1, 1, 1), (1, 2, 1), (2, 1, 1)]  # a repeated lap counts once
    race = [1, 1, 1, 2]
    prof = support.profile(comp, age, stint, race, reference_age=6)
    assert prof.stints["C2"][5:7] == [1, 1] and prof.races["C2"][5] == 1
    assert prof.stints["C3"][5] == 1 and sum(prof.stints["C3"]) == 1


def test_prior_averages_the_label_over_races_with_an_adjacent_code():
    """C3 nominated as MEDIUM and unsupported. Races nominating C2 or C4: their MEDIUM is C2,
    C3 (itself: excluded) or C4. Race-weighted mean; a race without an adjacent code and an
    unsupported substitute do not count."""
    current = {"HARD": "C2", "MEDIUM": "C3", "SOFT": "C4"}
    past = [
        {"HARD": "C1", "MEDIUM": "C2", "SOFT": "C3"},  # -> C2
        {"HARD": "C2", "MEDIUM": "C3", "SOFT": "C4"},  # -> C3 itself, excluded
        {"HARD": "C3", "MEDIUM": "C4", "SOFT": "C5"},  # -> C4
        {"HARD": "C3", "MEDIUM": "C4", "SOFT": "C5"},  # -> C4 (second race)
        {"HARD": "C4", "MEDIUM": "C5", "SOFT": "C6"},  # adjacent C4 -> C5, unsupported
        {"HARD": "C5", "MEDIUM": "C6", "SOFT": "C7"},  # no adjacent code
    ]
    values = {"C2": 2.0, "C4": 4.0, "C5": 5.0}
    got = support.prior("C3", current, past, {"C2", "C4"}, values)
    assert got == pytest.approx((2.0 + 4.0 + 4.0) / 3)
    assert support.prior("C3", current, past[1:2], {"C2", "C4"}, values) is None
    assert support.prior("C1", current, past, {"C2", "C4"}, values) is None  # not nominated


@pytest.fixture(scope="module")
def synthetic():
    cfg = SyntheticConfig(n_races=5, noise_sd=0.2)
    data = generate_laps(cfg)
    return cfg, data, adapter.history_at(data, 6)


def test_unsupported_origins_follow_the_window(synthetic):
    """With fewer than 3 training races no C-code is supported (R = 3); from race 3 on, all
    three are."""
    cfg, data, history_at = synthetic
    table = adapter.origin_table(data, ORIGIN_CFG, cfg.race_laps)
    flags = support.unsupported_origins(table, history_at, 6, TH)
    early = table["session_key"].astype(int) < 3
    assert flags[early].all() and not flags[~early].any()


def _noms(data, current):
    noms = adapter.nominations(data)
    return {**noms, 4: current}


def test_b2_uses_the_prior_for_a_compound_without_history(synthetic):
    """Race 4 nominates C2-C4; C4 has no history. Earlier races nominate C1-C3 (C3 is
    adjacent to C4, nominated SOFT there), so C4 takes C3's delta and d, and a C4 origin is
    forecast exactly as if it were on C3."""
    cfg, data, history_at = synthetic
    noms = _noms(data, {"HARD": "C2", "MEDIUM": "C3", "SOFT": "C4"})
    model = B2(CFG, noms)
    fit = model.fit(history_at(4))
    assert fit.supported == {"C1", "C2", "C3"}
    used = race_parameters(fit, 4, noms)
    assert (used.delta["C4"], used.d["C4"]) == (fit.delta["C3"], fit.d["C3"])
    table = adapter.origin_table(data, ORIGIN_CFG, cfg.race_laps)
    grid = harness.forecast_grid({c: v[table["session_key"] == 4] for c, v in table.items()}, 15)
    c3 = (grid["compound_code"] == "C3") & grid["eligible"].astype(bool)
    as_c4 = {**grid, "compound_code": np.where(c3, "C4", grid["compound_code"]).astype(object)}
    out = model.predict(fit, as_c4)
    assert c3.any() and np.isfinite(out[c3]).all()
    assert np.array_equal(out[c3], model.predict(fit, grid)[c3])


def test_b2_never_uses_the_fitted_values_of_an_unsupported_compound(synthetic):
    """C3 has history but is declared unsupported: its fitted delta and d are dropped. The
    only substitute (SOFT at races with C2 or C4 nominated) is C3 itself, so no prior exists
    and C3 forecasts are NaN."""
    cfg, data, history_at = synthetic
    noms = adapter.nominations(data)
    model = B2(CFG, noms)
    fit = replace(model.fit(history_at(4)), supported=frozenset({"C1", "C2"}))
    used = race_parameters(fit, 4, noms)
    assert "C3" not in used.d and set(used.d) == {"C1", "C2"}
    table = adapter.origin_table(data, ORIGIN_CFG, cfg.race_laps)
    grid = harness.forecast_grid({c: v[table["session_key"] == 4] for c, v in table.items()}, 15)
    out = model.predict(fit, grid)
    on_c3 = grid["compound_code"] == "C3"
    assert on_c3.any() and np.isnan(out[on_c3]).all()


def test_l9_prior_uses_only_nominations_and_history(synthetic):
    """The prior for C4 at race 4 is unchanged when the target race and later races change
    (lap times and nominations): only training races and their nominations enter."""
    cfg, data, history_at = synthetic
    current = {"HARD": "C2", "MEDIUM": "C3", "SOFT": "C4"}
    noms = _noms(data, current)
    later = replace(data, lap_time=np.where(data.race_id >= 4, data.lap_time + 5.0, data.lap_time))
    other = {**noms, 5: {"HARD": "C4", "MEDIUM": "C5", "SOFT": "C6"}}
    a = race_parameters(B2(CFG, noms).fit(history_at(4)), 4, noms)
    b = race_parameters(B2(CFG, other).fit(adapter.history_at(later, 6)(4)), 4, other)
    assert (a.delta["C4"], a.d["C4"]) == (b.delta["C4"], b.d["C4"])
