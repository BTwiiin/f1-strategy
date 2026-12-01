"""Support per training window and the prior for unsupported compounds (M5: B1, support
and prior) on synthetic data, including L9 (the prior uses only nominations and history)
and B2's use of the prior."""

from dataclasses import replace

import numpy as np
import pytest

from f1_strategy.forecast import harness, support
from f1_strategy.forecast.b1 import B1, B1Config
from f1_strategy.forecast.b2 import B2, B2Config, B2Fit, fit_history, mu_hat, race_parameters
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


def _with_stray_lap(history: harness.History, code: str) -> harness.History:
    """One extra lap on ``code`` in an existing driver-race, as the single C5 laps that made
    2023 history fits rank-deficient."""
    h = history.laps
    laps = {c: np.append(v, v[0]) for c, v in h.items()}
    laps["compound_code"] = laps["compound_code"].astype(object)
    laps["compound_code"][-1] = code
    laps["stint_number"][-1] = 99
    return replace(history, laps=laps)


def test_a_stray_lap_on_a_rare_code_does_not_break_the_fit(synthetic):
    """With every lap in the fit, a single C5 lap makes delta_C5 and d_C5 collinear and the
    design rank-deficient. C5 is unsupported, so its laps leave the fit (D16): B1 and B2
    are exactly the fits without the stray lap, and C5 stays unsupported."""
    _, _, history_at = synthetic
    clean = history_at(4)
    stray = _with_stray_lap(clean, "C5")
    h = stray.laps
    group = np.array(
        [f"{a}:{b}" for a, b in zip(h["session_key"], h["driver_number"], strict=True)]
    )
    raw = fit_history(
        group, h["compound_code"].astype(str), h["tyre_age"].astype(int),
        h["lap_number"].astype(int), h["lap_duration"].astype(float), 6, 1.345,
    )  # fmt: skip
    assert raw is None

    a, b = B2(CFG).fit(clean), B2(CFG).fit(stray)
    assert b is not None and "C5" not in b.supported and "C5" not in b.compounds
    assert (b.delta, b.d, b.g, b.races) == (a.delta, a.d, a.g, a.races)
    b1 = B1Config(reference_age=6, min_stints_per_cell=10, min_races_per_cell=3, support=TH)
    p, q = B1(b1).fit(clean), B1(b1).fit(stray)
    assert q is not None and q.used == p.used and q.supported == p.supported
    assert all(np.array_equal(q.table[c], p.table[c]) for c in p.table)


def test_mu_values_own_laps_on_an_unsupported_code_with_the_prior():
    """The driver's previous stint is on C3: it has fitted values but is unsupported, so the
    forecast and mu use the prior (C2's values: SOFT at race 1, which nominates C2,
    adjacent to C3). mu is the level exactly when own laps follow the prior, and never uses
    C3's fitted values; with no prior, mu is NaN, never computed by skipping those laps."""
    fit = B2Fit(
        compounds=("C1", "C2", "C3"),
        delta={"C1": 0.0, "C2": -0.3, "C3": -0.9},
        d={"C1": 0.02, "C2": 0.05, "C3": 0.12},
        g=0.05,
        scale=0.3,
        iterations=1,
        supported=frozenset({"C1", "C2"}),
        races=(0, 1),
    )
    current = {"HARD": "C1", "MEDIUM": "C2", "SOFT": "C3"}
    noms = {
        0: {"HARD": "C1", "MEDIUM": "C2", "SOFT": "C3"},  # SOFT is C3 itself: excluded
        1: {"HARD": "C0", "MEDIUM": "C1", "SOFT": "C2"},  # SOFT is C2: the substitute
        9: current,
    }
    used = race_parameters(fit, 9, noms)
    assert (used.delta["C3"], used.d["C3"]) == (fit.delta["C2"], fit.d["C2"])

    level = 90.0

    def lap(n, f):
        return (n, "C3", n, level + f.delta["C3"] + f.d["C3"] * (n - 6) - f.g * n)

    own = tuple(lap(n, used) for n in range(6, 14))  # previous stint on C3, ages 6..13
    assert mu_hat(used, own, fallback=False, cfg=CFG) == pytest.approx(level, abs=1e-9)
    assert mu_hat(fit, own, fallback=False, cfg=CFG) != pytest.approx(level, abs=1e-3)

    # Through predict: an origin on C1 after the C3 stint.
    grid = {
        "session_key": np.array([9, 9]),
        "origin_row": np.array([0, 0]),
        "own_laps": np.array([own, own], dtype=object),
        "mu_fallback": np.array([False, False]),
        "compound_code": np.array(["C1", "C1"], dtype=object),
        "tyre_age": np.array([1, 2]),
        "lap_number": np.array([14, 15]),
        "stint_lap": np.array([1, 2]),
    }
    out = B2(CFG, noms).predict(fit, grid)
    expected = level + fit.d["C1"] * (np.array([1, 2]) - 6) - fit.g * np.array([14, 15])
    assert out == pytest.approx(expected, abs=1e-9)

    # No prior for C3 (race 1 missing): mu is NaN even with a C1 lap among the own laps.
    no_prior = race_parameters(fit, 9, {0: noms[0], 9: current})
    assert "C3" not in no_prior.d
    mixed = (*own, (14, "C1", 1, level - fit.g * 14 + fit.d["C1"] * -5))
    assert np.isnan(mu_hat(no_prior, mixed, fallback=False, cfg=CFG))
