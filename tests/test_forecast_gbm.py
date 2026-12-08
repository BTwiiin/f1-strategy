"""GBM (D8, D31, D32 and the D31 implementation notes) on synthetic data only: no real GBM fit
exists before the recorded S12 check. Exact base-feature list, two runs bit-identical, L14
(training and early-stopping races before the target race), fallback rows equal B2 bit for bit,
L2 and L14b for the synthetic F3a, the neutral team extension, and the summaries on fabricated
values. Development seeds only (1000-1009); the slow test computes no check criterion."""

from dataclasses import replace

import numpy as np
import pytest

from f1_strategy import config
from f1_strategy.forecast import harness, origins
from f1_strategy.forecast.gbm import BASE_FEATURES, GBM, GBMConfig, folds
from f1_strategy.synthetic import adapter, gbm_check
from f1_strategy.synthetic.generator import SyntheticConfig, generate_laps
from f1_strategy.synthetic.teams import TeamConfig, effect, with_teams

CFG = GBMConfig.from_config()
OCFG = origins.OriginConfig.from_config()
GEN = SyntheticConfig(seed=1000, n_races=12, noise_sd=0.39)
TEAMS = TeamConfig(degradation_sd=0.04)
TARGET = 11  # the last race; its window holds races 0..10
LAP6 = CFG.b2.first_training_race_lap


@pytest.fixture(scope="module")
def data():
    return with_teams(generate_laps(GEN), GEN, TEAMS)


def _model(data, features=True, cfg=CFG, **kw):
    f = gbm_check.F3a(data, GEN, TEAMS, cfg) if features else None
    return GBM(cfg, adapter.nominations(data), f, **kw)


def _grid(data, race=TARGET):
    table = adapter.origin_table(data, OCFG, GEN.race_laps)
    keep = np.array([s == race for s in table["session_key"]]) & table["eligible"].astype(bool)
    return harness.forecast_grid({c: v[keep] for c, v in table.items()}, 15)


def _fit_predict(data, **kw):
    gbm = _model(data, **kw)
    fit = gbm.fit(adapter.history_at(data, LAP6)(TARGET))
    return gbm, fit, gbm.predict(fit, _grid(data))


@pytest.fixture(scope="module")
def fitted(data):
    return _fit_predict(data)


# --- configuration and features --------------------------------------------------------------


def test_config_is_the_gbm_section():
    g = config.load("model")["gbm"]
    p = CFG.params(1.0)
    assert (p["num_leaves"], p["min_data_in_leaf"], p["learning_rate"]) == (7, 200, 0.05)
    assert (CFG.max_trees, CFG.early_stopping_rounds, CFG.cv_folds) == (2000, 100, 5)
    assert p["deterministic"] is True and p["num_threads"] == 1 and p["seed"] == 0
    assert p["objective"] == "huber" and CFG.huber_alpha_scale == g["huber_alpha_scale"]
    assert (CFG.min_training_rows, CFG.min_early_stopping_races) == (2000, 2)


def test_exact_base_feature_list(data, fitted):
    assert BASE_FEATURES == ("c_code_index", "tyre_age", "race_lap")
    assert _model(data, features=False).feature_names == BASE_FEATURES
    _, fit, _ = fitted
    assert fit.booster.feature_name() == [*BASE_FEATURES, "f3a"]


def test_folds_are_contiguous_in_the_given_order():
    assert folds(list(range(12)), 5) == [[0, 1, 2], [3, 4, 5], [6, 7], [8, 9], [10, 11]]
    assert folds([3, 1, 2], 5) == [[3], [1], [2]]


# --- determinism, L14, fallback --------------------------------------------------------------


def test_two_runs_are_bit_identical(data, fitted):
    _, fit, out = fitted
    _, fit2, out2 = _fit_predict(data)
    assert fit.fallback is None and np.isfinite(out).any()
    assert fit.booster.model_to_string() == fit2.booster.model_to_string()
    assert out.tobytes() == out2.tobytes()


def test_l14_training_and_early_stopping_races_precede_the_target(fitted):
    _, fit, _ = fitted
    assert fit.races == tuple(range(TARGET))
    assert fit.early_stopping_races == (9, 10)  # floor(0.2 x 11) = 2, the last ones
    assert fit.fitting_races + fit.early_stopping_races == fit.races
    assert all(r < TARGET for f in fit.fold_races for r in f)
    assert sorted(r for f in fit.fold_races for r in f) == list(fit.races)


def test_l14_race_order_decides_the_early_stopping_races(data):
    gbm = _model(data, features=False, race_order=lambda rs: sorted(rs, reverse=True))
    fit = gbm.fit(adapter.history_at(data, LAP6)(TARGET))
    assert fit.early_stopping_races == (1, 0) and fit.fold_races[0] == (10, 9, 8)


def test_fallback_rows_equal_b2_bit_for_bit(data, fitted):
    """Rows beyond A_max(c) and rows on a C-code without support take B2 exactly; the other
    rows get a correction."""
    gbm, fit, _ = fitted
    grid = _grid(data)
    n = grid["stint_lap"].size
    beyond, unsupported = np.arange(n) % 3 == 1, np.arange(n) % 3 == 2
    lim = np.array([fit.a_max[c] for c in grid["compound_code"]])
    grid["tyre_age"] = np.where(beyond, lim + 1 + np.arange(n) % 4, grid["tyre_age"].astype(int))
    grid["compound_code"] = np.where(unsupported, "C4", grid["compound_code"]).astype(object)
    out, b2 = gbm.predict(fit, grid), gbm.b2.predict(fit.b2, grid)
    off = beyond | unsupported
    assert np.array_equal(out[off], b2[off], equal_nan=True)
    assert out[off].tobytes() == b2[off].tobytes()
    assert not gbm.active(fit, grid, b2)[off].any()
    assert np.all(np.isfinite(out[~off])) and np.any(out[~off] != b2[~off])


def test_window_fallback_equals_b2_everywhere(data):
    cfg = replace(CFG, min_training_rows=10**9)
    gbm, fit, out = _fit_predict(data, cfg=cfg)
    assert fit.fallback == "min_training_rows" and fit.booster is None
    b2 = gbm.b2.predict(fit.b2, _grid(data))
    assert out.tobytes() == b2.tobytes()


# --- L2 and L14b (synthetic) -----------------------------------------------------------------


def _rewrite(data, mask):
    """Lap times of the masked rows rewritten (every later record changes)."""
    t = data.lap_time.copy()
    t[mask] = t[mask] + 7.0 + 0.1 * data.tyre_age[mask]
    return replace(data, lap_time=t)


def test_l2_forecasts_unchanged_when_records_from_t0_on_are_rewritten(data, fitted):
    """Everything known from the origin's out-lap on (its race from that lap, later races) is
    rewritten: the GBM forecasts of that origin are unchanged, and the rewrite is effective."""
    _, _, out = fitted
    grid = _grid(data)
    row = int(grid["origin_row"][grid["stint_number"] == 2][0])
    sel = grid["origin_row"] == row
    lap0 = int(grid["lap_start"][sel][0])
    mask = (data.race_id > TARGET) | ((data.race_id == TARGET) & (data.lap >= lap0))
    other = _rewrite(data, mask)
    _, _, out2 = _fit_predict(other)
    grid2 = _grid(other)
    sel2 = grid2["origin_row"] == row
    assert out2[sel2].tobytes() == out[sel].tobytes()
    _, _, later = _fit_predict(_rewrite(data, data.race_id == 3))
    assert later[sel].tobytes() != out[sel].tobytes()


def test_l14b_f3a_of_a_training_row_uses_only_races_before_it(data):
    """F3a of a training lap in race q (as of q's start) is unchanged when every lap of races
    q, q+1, ... is rewritten; rewriting an earlier race changes it."""
    q = 9
    laps = adapter.history_at(data, LAP6)(TARGET).laps
    rows = laps["session_key"] == q
    sub = {c: v[rows] for c, v in laps.items()}
    f = gbm_check.F3a(data, GEN, TEAMS, CFG).training(sub)
    assert np.isfinite(f).mean() > 0.5  # cells below the race rule stay missing
    later = gbm_check.F3a(_rewrite(data, data.race_id >= q), GEN, TEAMS, CFG).training(sub)
    assert f.tobytes() == later.tobytes()
    earlier = gbm_check.F3a(_rewrite(data, data.race_id == q - 1), GEN, TEAMS, CFG).training(sub)
    assert f.tobytes() != earlier.tobytes()


# --- team extension --------------------------------------------------------------------------


def test_neutral_team_extension_leaves_the_generator_output_byte_identical():
    plain = generate_laps(GEN)
    same = with_teams(plain, GEN, TeamConfig())
    assert same is plain
    again = generate_laps(GEN)
    for name in ("lap_time", "tyre_age", "compound", "driver_id", "race_id", "lap"):
        assert getattr(again, name).tobytes() == getattr(plain, name).tobytes()


def test_team_effect_is_the_shift_times_age_minus_the_generator_reference():
    plain = generate_laps(GEN)
    teamed = with_teams(plain, GEN, TEAMS)
    shift = np.random.default_rng(10000).normal(0, 0.04, (10, 3))
    i = np.array([GEN.compounds.index(c) for c in plain.compound])
    want = shift[plain.driver_id // 2, i] * (plain.tyre_age - GEN.reference_age)
    np.testing.assert_array_equal(teamed.lap_time - plain.lap_time,
                                  (plain.lap_time + want) - plain.lap_time)  # fmt: skip
    np.testing.assert_allclose(effect(plain.driver_id, plain.compound, plain.tyre_age, GEN,
                                      TEAMS), want)  # fmt: skip


# --- summaries on fabricated values ----------------------------------------------------------


def _seed(err: dict[str, float]):
    lap = np.tile(np.arange(1, 16), 10)
    return {"abs_err": {m: np.full(lap.size, v) for m, v in err.items()}, "stint_lap": lap}


def test_summaries():
    chk = gbm_check.GBMCheckConfig.from_config()
    null = gbm_check.summarise_null(chk, [_seed({"B2": 1.0, "GBM": 1.005})] * 3)
    assert null["passed"] and null["ratio"][10] == pytest.approx(1.005)
    assert not gbm_check.summarise_null(chk, [_seed({"B2": 1.0, "GBM": 1.02})])["passed"]
    team = gbm_check.summarise_team(
        chk, [_seed({"B2": 1.0, "GBM": 0.97, "oracle_R": 0.95, "oracle_A": 0.8})] * 3
    )
    assert team["share_R"][5] == pytest.approx(0.6) and team["share_A"][5] == pytest.approx(0.15)
    assert team["passed"]
    worse = gbm_check.summarise_team(
        chk, [_seed({"B2": 1.0, "GBM": 0.98, "oracle_R": 0.95, "oracle_A": 0.8})]
    )
    assert not worse["passed"] and worse["share_R"][15] == pytest.approx(0.4)


@pytest.mark.slow
def test_check_executes_on_development_seeds():
    """Execution only on seeds 1000-1002, both variants: every window fits a GBM, F3a exists
    for the scored races, forecasts are finite. No ratio or share is evaluated."""
    chk = replace(gbm_check.GBMCheckConfig.from_config(), team_degradation_sd=0.04)
    seeds = range(1000, 1000 + chk.slow_test_seeds)
    runs = gbm_check.execute(chk, seeds)
    assert len(runs) == 2 * chk.slow_test_seeds
    for r in runs:
        assert not r["windows"]["fallback"] and r["abs_err"]["GBM"].size > 0
        assert all(np.isfinite(v).all() for v in r["abs_err"].values())
        if r["variant"] == "team":
            assert set(r["abs_err"]) == {"B2", "GBM", "oracle_R", "oracle_A"}
            assert r["f3a"]["missing_share_target_laps"] == 0.0
