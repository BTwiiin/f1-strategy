"""GAM (D7, D30) on synthetic data only (no real GAM fit before the recorded check, D30):
the spline basis, zero at the reference age, s(l) sum to zero, B2 nested (no penalty
reproduces B2's estimator, a very large penalty gives B2's fit), D4's fallback path,
extrapolation, the prior, L7 through the synthetic history and L2 on the scrambled synthetic
copy. Development seeds only (1000-1019), never the check's seeds 0-19."""

from dataclasses import replace

import numpy as np
import pytest
from scramble import scrambled_copy
from test_canonical import DEV, RACE, _build, at, load_references, rich_api

from f1_strategy import config
from f1_strategy.data.access import Access
from f1_strategy.forecast import b2, gam, harness, origins, scoring
from f1_strategy.forecast.b2 import B2, B2Config
from f1_strategy.forecast.gam import GAM, GAMConfig, Term, huber_irls
from f1_strategy.forecast.information import AsOf
from f1_strategy.synthetic import adapter
from f1_strategy.synthetic.generator import SyntheticConfig, generate_laps

CFG = GAMConfig.from_config()
REF = CFG.b2.reference_age
SEED = 1000  # development seed (the check uses 0-19)


@pytest.fixture(scope="module")
def data():
    return generate_laps(SyntheticConfig(seed=SEED, n_races=8, noise_sd=0.39))


@pytest.fixture(scope="module")
def history(data):
    return adapter.history_at(data, CFG.b2.first_training_race_lap)(8)


@pytest.fixture(scope="module")
def fit(history):
    return GAM(CFG).fit(history)


def _arrays(history):
    from f1_strategy.forecast import support

    h, _ = support.supported_history(history, REF, CFG.b2.support)
    h = h.laps
    group = np.array(
        [f"{s}:{d}" for s, d in zip(h["session_key"], h["driver_number"], strict=True)]
    )
    return (group, h["compound_code"].astype(str), h["tyre_age"].astype(int),
            h["lap_number"].astype(int), h["lap_duration"].astype(float))  # fmt: skip


# --- basis -----------------------------------------------------------------------------------


def test_basis_has_14_columns_sums_to_one_and_has_the_right_derivative():
    t = Term.build(1, 25, 10, 3)
    x = np.linspace(1, 25, 97)
    rows = t.raw_rows(x)
    assert rows.shape == (97, 14)
    np.testing.assert_allclose(rows.sum(axis=1), 1.0, atol=1e-12)
    coef = np.random.default_rng(SEED).normal(size=14)
    eps = 1e-6
    for x0 in (1.0, 7.3, 25.0):
        num = (gam._bspline(np.array([min(x0 + eps, 25)]), t.knots, 3) @ coef
               - gam._bspline(np.array([max(x0 - eps, 1)]), t.knots, 3) @ coef) / (
                   min(x0 + eps, 25) - max(x0 - eps, 1))  # fmt: skip
        np.testing.assert_allclose(gam._dbspline(np.array([x0]), t.knots, 3) @ coef, num, atol=1e-5)


def test_extrapolation_continues_linearly_with_the_boundary_slope():
    t = Term.build(1, 25, 10, 3)
    t = replace(t, coef=np.random.default_rng(SEED + 1).normal(size=14))
    slope_hi = float((gam._dbspline(np.array([25.0]), t.knots, 3) @ t.coef)[0])
    slope_lo = float((gam._dbspline(np.array([1.0]), t.knots, 3) @ t.coef)[0])
    f = t(np.array([25.0, 27.0, 31.0, 1.0, -2.0]))
    np.testing.assert_allclose(f[1:3] - f[0], slope_hi * np.array([2.0, 6.0]), atol=1e-12)
    np.testing.assert_allclose(f[4] - f[3], slope_lo * -3.0, atol=1e-12)


def test_a_line_is_in_the_penalty_null_space():
    """Equal knot spacing: a linear function has a zero second-difference penalty."""
    t = Term.build(6, 57, 10, 3)
    x = np.linspace(6, 57, 50)
    coef = np.linalg.lstsq(t.raw_rows(x), 0.3 - 0.05 * x, rcond=None)[0]
    np.testing.assert_allclose(t.raw_rows(x) @ coef, 0.3 - 0.05 * x, atol=1e-10)
    np.testing.assert_allclose(t.penalty_root() @ coef, 0.0, atol=1e-10)


# --- constraints and nesting -----------------------------------------------------------------


def test_zero_at_the_reference_age(fit):
    for c in fit.compounds:
        assert abs(float(fit.age[c](np.array([float(REF)]))[0])) < 1e-12
        assert fit.age[c].lo == 1 and fit.age[c].hi == fit.a_max[c]


def test_lap_trend_sums_to_zero_over_the_training_laps(fit, history):
    from f1_strategy.forecast import support

    h, _ = support.supported_history(history, REF, CFG.b2.support)
    lap = h.laps["lap_number"].astype(float)
    assert abs(float(fit.lap(lap).sum())) < 1e-8 * lap.size
    assert fit.lap.lo == CFG.b2.first_training_race_lap and fit.lap.hi == lap.max()


def test_no_penalty_reproduces_b2s_estimator(history):
    group, comp, age, lap, y = _arrays(history)
    codes = tuple(sorted(set(comp.tolist())))
    x = b2.design(comp, age, lap, codes, REF)
    res = huber_irls(x, y, group, np.zeros((x.shape[1], x.shape[1])), CFG.b2.huber_k)
    ref = b2.fit_history(group, comp, age, lap, y, REF, CFG.b2.huber_k)
    nc = len(codes)
    got = [*res.coef[: nc - 1], *res.coef[nc - 1 : 2 * nc - 1], res.coef[-1]]
    want = [*(ref.delta[c] for c in codes[1:]), *(ref.d[c] for c in codes), ref.g]
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)
    assert res.iterations == ref.iterations
    np.testing.assert_allclose(res.scale, ref.scale, rtol=0, atol=1e-9)


def test_fallback_path_matches_b2s_fallback(history, monkeypatch):
    """D4's fallback (scale frozen after MAX_ITER, fixed-scale IRLS) on the same path as B2."""
    monkeypatch.setattr(b2, "MAX_ITER", 2)
    group, comp, age, lap, y = _arrays(history)
    codes = tuple(sorted(set(comp.tolist())))
    x = b2.design(comp, age, lap, codes, REF)
    res = huber_irls(x, y, group, np.zeros((x.shape[1], x.shape[1])), CFG.b2.huber_k)
    ref = b2.fit_history(group, comp, age, lap, y, REF, CFG.b2.huber_k)
    assert ref.iterations > 2 and res.iterations > 2
    np.testing.assert_allclose(res.coef[-1], ref.g, rtol=0, atol=1e-8)
    fit = GAM(CFG).fit(history, lambdas=dict.fromkeys((*codes, gam.LAP), 10.0))
    assert fit.iterations > 2 and np.isfinite(fit.g)


def test_fallback_raises_when_it_does_not_converge(history, monkeypatch):
    monkeypatch.setattr(b2, "MAX_ITER", 1)
    monkeypatch.setattr(b2, "MAX_ITER_FIXED", 1)
    group, comp, age, lap, y = _arrays(history)
    x = b2.design(comp, age, lap, tuple(sorted(set(comp.tolist()))), REF)
    with pytest.raises(RuntimeError, match="GAM Huber fit did not converge"):
        huber_irls(x, y, group, np.zeros((x.shape[1], x.shape[1])), CFG.b2.huber_k)


def test_a_very_large_penalty_gives_b2(fit, history):
    # 1e8: far above the grid, yet well enough conditioned for IRLS to converge to TOL.
    big = GAM(CFG).fit(history, lambdas=dict.fromkeys(fit.lambdas, 1e8))
    ref = B2(CFG.b2).fit(history)
    assert abs(big.g - ref.g) < 1e-6
    for c in ref.compounds:
        assert abs(big.d[c] - ref.d[c]) < 1e-6 and abs(big.delta[c] - ref.delta[c]) < 1e-5
        a = np.arange(1.0, 60.0)  # extrapolation included: the boundary slope of a line
        np.testing.assert_allclose(big.age[c](a), ref.d[c] * (a - REF), atol=1e-4)


def test_no_fit_exactly_when_b2_has_none():
    # One stint per driver-race: tyre age and race lap move together, so B2 is rank-deficient.
    rng = np.random.default_rng(SEED)
    lap = np.tile(np.arange(6, 30), 6)
    group = np.repeat([f"{r}:1" for r in range(6)], 24)
    comp = np.repeat(np.array(["C1", "C2", "C3"] * 2), 24)
    age = lap - 5
    y = 90 + rng.normal(0, 0.3, lap.size)
    a_max = dict.fromkeys(("C1", "C2", "C3"), 24)
    assert b2.fit_history(group, comp, age, lap, y, REF, CFG.b2.huber_k) is None
    assert gam.fit_history(group, comp, age, lap, y, a_max, CFG) is None
    assert GAM(CFG).fit(adapter.history_at(generate_laps(SyntheticConfig()), 6)(0)) is None


def test_gcv_picks_from_the_grid_and_records_every_penalty(fit):
    assert set(fit.lambdas) == {*fit.compounds, gam.LAP}
    assert set(fit.lambdas.values()) <= set(CFG.lambda_grid)
    assert fit.edf > 0 and np.isfinite(fit.gcv)


def test_config_refuses_unimplemented_settings(monkeypatch):
    real = config.load

    def load(name):
        out = real(name)
        if name == "model":
            out = out | {"gam": out["gam"] | {"extrapolation": "b2_slope"}}
        return out

    monkeypatch.setattr(config, "load", load)
    with pytest.raises(ValueError, match="extrapolation"):
        GAMConfig.from_config()


def test_unsupported_code_takes_the_prior_line(fit, monkeypatch):
    seen = {}

    def prior(code, current, past, ok, values):
        seen.update(values)
        return np.array([0.4, 0.07])

    monkeypatch.setattr(gam.support, "prior", prior)
    f = replace(fit, supported=frozenset(fit.compounds), races=(1,))
    noms = {1: {"HARD": "C1"}, 99: {"HARD": "C2", "MEDIUM": "C3", "SOFT": "C4"}}
    delta, age = gam.race_terms(f, 99, noms, REF)
    assert delta["C4"] == 0.4
    np.testing.assert_allclose(age["C4"](np.array([6.0, 10.0])), [0.0, 0.28])
    assert seen == {c: (fit.delta[c], fit.d[c]) for c in fit.compounds}


# --- leakage ---------------------------------------------------------------------------------


def test_l7_fit_reads_only_earlier_races(data):
    """Rewriting every lap of the target race and later races leaves the fit identical."""
    race = 6
    before = GAM(CFG).fit(adapter.history_at(data, 6)(race))
    later = data.race_id >= race
    lap_time = data.lap_time.copy()
    lap_time[later] = 200.0 + np.random.default_rng(SEED).normal(0, 5, later.sum())
    other = replace(data, lap_time=lap_time)
    assert not np.array_equal(other.lap_time, data.lap_time)
    after = GAM(CFG).fit(adapter.history_at(other, 6)(race))
    assert after.lambdas == before.lambdas and after.g == before.g
    for c in before.compounds:
        assert np.array_equal(after.age[c].coef, before.age[c].coef)
    assert set(adapter.history_at(data, 6)(race).laps["session_key"].tolist()) <= set(range(race))


@pytest.fixture
def references(tmp_path):
    csv = tmp_path / "events.csv"
    csv.write_text(
        "season,meeting_key,meeting_name,event_rules,race_laps,hard,medium,soft,source\n"
        "2024,1,Test Grand Prix,,20,C1,C2,C3,https://example.test/nomination\n"
    )
    return load_references(csv)


ORIGIN_CFG = origins.OriginConfig(
    min_clean_laps_before_origin=3, first_training_race_lap=6, min_mu_laps=3, max_stint_lap=15
)


def _gam_forecasts(db_dir, frame, history):
    acc = Access("dev", db_dir, dev_seasons=DEV)
    try:
        table = origins.origin_table(AsOf(acc), frame, ORIGIN_CFG)
        return harness.run(table, lambda sk: history, [GAM(CFG)], 15)
    finally:
        acc.close()


def test_l2_gam_forecasts_ignore_records_known_after_t0(tmp_path, references):
    """As B2's L2 test: GAM parameters from generator history, driver levels from the own laps
    read through AsOf at t0; scrambling every record known from driver 1's t0 (540) on leaves
    that origin's forecasts bit-identical, and driver 2's origin (722) changes."""
    cfg = SyntheticConfig(seed=SEED, n_races=4, noise_sd=0.2)
    hist = adapter.history_at(generate_laps(cfg), 6)(cfg.n_races)
    db = _build(tmp_path, rich_api(), references)
    acc = Access("dev", db, dev_seasons=DEV)
    try:
        frame = scoring.origin_frame(acc)
    finally:
        acc.close()
    cut = at(540)
    scrambled = scrambled_copy(db / "dev.duckdb", tmp_path / "scrambled", cut).parent
    grid, full = _gam_forecasts(db, frame, hist)
    _, other = _gam_forecasts(scrambled, frame, hist)
    before = np.array([t <= cut for t in grid["t0"]])
    assert before.any() and (~before).any() and RACE in set(grid["session_key"].tolist())
    assert np.isfinite(full["GAM"][before]).all()
    assert np.array_equal(full["GAM"][before], other["GAM"][before], equal_nan=True)
    assert not np.array_equal(full["GAM"][~before], other["GAM"][~before], equal_nan=True)


def test_b2_config_is_the_gams_b2_part():
    assert B2Config.from_config() == CFG.b2


def test_a_single_supported_code_has_no_delta_column():
    rng = np.random.default_rng(SEED)
    rows = [
        (f"{r}:{d}", "C2", j + 1, s0 + j)
        for r in range(6)
        for d in range(4)
        for s0, n in ((6, 15), (21, 20))
        for j in range(n)
    ]
    group, comp, age, lap = (np.array(v) for v in zip(*rows, strict=True))
    y = 90 + 0.05 * (age - REF) - 0.06 * lap + rng.normal(0, 0.3, lap.size)
    fit = gam.fit_history(group, comp, age.astype(int), lap.astype(int), y, {"C2": 20}, CFG)
    assert fit.compounds == ("C2",) and fit.delta == {"C2": 0.0} and np.isfinite(fit.g)
