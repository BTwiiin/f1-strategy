"""B2 (M5: structural baseline; D1-D4, D16) on synthetic data: the estimator, the driver
level at t0, and L2 (forecasts unchanged when future records change) for B2 through the
reader of the driver's own laps."""

import numpy as np
import pytest
from scramble import scrambled_copy
from test_canonical import DEV, RACE, _build, at, load_references, rich_api

from f1_strategy.analysis import stats
from f1_strategy.data.access import Access
from f1_strategy.forecast import harness, origins, scoring
from f1_strategy.forecast.b2 import B2, B2Config, fit_history, huber_location, mu_hat
from f1_strategy.forecast.information import AsOf
from f1_strategy.simulation.support import SupportThresholds
from f1_strategy.synthetic import adapter
from f1_strategy.synthetic.generator import SyntheticConfig, generate_laps

SUPPORT = SupportThresholds(
    min_stints_per_age=10, min_races_per_age=3, min_circuit_races=1, extrapolation_margin_laps=3
)
CFG = B2Config(reference_age=6, huber_k=1.345, first_training_race_lap=6, support=SUPPORT)
ORIGIN_CFG = origins.OriginConfig(
    min_clean_laps_before_origin=3, first_training_race_lap=6, min_mu_laps=3, max_stint_lap=15
)


def _fit(history):
    return B2(CFG).fit(history)


def _true(cfg: SyntheticConfig, ref: int = 6):
    """True delta (relative to the first compound, at age ``ref``), d and g."""
    off, deg = np.asarray(cfg.pace_offset), np.asarray(cfg.degradation)
    level = off + deg * (ref - cfg.reference_age)
    return (
        dict(zip(cfg.compounds, (level - level[0]).tolist(), strict=True)),
        dict(zip(cfg.compounds, deg.tolist(), strict=True)),
        cfg.common_trend_gain,
    )


def test_within_irls_matches_the_explicit_design():
    """Absorbing the driver-race intercepts gives the same Huber fit as the full one-hot
    design of the M4 analysis (stats.huber_fit), on heavy-tailed data."""
    cfg = SyntheticConfig(n_races=3, n_drivers=8, noise_sd=0.4, noise_df=4.0, seed=5)
    h = adapter.history_at(generate_laps(cfg), 6)(cfg.n_races).laps
    group = np.array(
        [f"{s}:{d}" for s, d in zip(h["session_key"], h["driver_number"], strict=True)]
    )
    comp, age = h["compound_code"].astype(str), h["tyre_age"].astype(int)
    lap, y = h["lap_number"].astype(int), h["lap_duration"].astype(float)
    fit = fit_history(group, comp, age, lap, y, 6, 1.345)
    x, names = stats.b2_design(group, comp, age, lap, 6)
    ref = dict(zip(names, stats.huber_fit(x, y, k=1.345)[0], strict=True))
    assert fit.iterations > 1
    assert fit.g == pytest.approx(ref["g"], abs=1e-8)
    for c in fit.compounds:
        assert fit.d[c] == pytest.approx(ref[f"d:{c}"], abs=1e-8)
        assert fit.delta[c] == pytest.approx(ref.get(f"delta:{c}", 0.0), abs=1e-8)


def test_exact_recovery_on_noise_free_data():
    """Noise-free generator: the history fit returns the true delta, d and g, and the
    walk-forward forecasts equal the true lap times on every clean target."""
    cfg = SyntheticConfig(n_races=6, noise_sd=0.0)
    data = generate_laps(cfg)
    fit = _fit(adapter.history_at(data, 6)(cfg.n_races))
    delta, d, g = _true(cfg)
    assert fit.g == pytest.approx(g, abs=1e-9)
    assert fit.d == pytest.approx(d, abs=1e-9)
    assert fit.delta == pytest.approx(delta, abs=1e-9)

    table = adapter.origin_table(data, ORIGIN_CFG, cfg.race_laps)
    grid, out = harness.run(table, adapter.history_at(data, 6), [B2(CFG)], 15)
    target = adapter.targets(data, 15)
    gi, ti = scoring.align(grid, target)
    # Races 0-2 have fewer than 3 training races, so no C-code is supported there (R = 3)
    # and no supported C-code exists for a prior: NaN.
    early = grid["session_key"][gi] < 3
    assert np.isnan(out["B2"][gi][early]).all()
    scored = ~early & grid["eligible"][gi].astype(bool)  # ineligible origins stay NaN
    pred, obs = out["B2"][gi][scored], target["lap_duration"][ti][scored].astype(float)
    assert pred.size > 500
    assert np.abs(pred - obs).max() < 1e-8


def test_huber_location_minimises_the_huber_loss():
    r = np.array([0.1, -0.2, 0.05, 0.3, 4.0])  # one slow outlier
    m = huber_location(r, scale=0.2, k=1.345)
    grid = np.linspace(-1, 1, 200_001)
    c = 1.345 * 0.2
    loss = [np.where(np.abs(r - v) <= c, 0.5 * (r - v) ** 2, c * np.abs(r - v) - 0.5 * c * c).sum()
            for v in grid]  # fmt: skip
    assert m == pytest.approx(grid[int(np.argmin(loss))], abs=1e-5)
    assert np.median(r) <= m < r.mean()


def test_mu_uses_race_laps_from_6_unless_flagged_fallback():
    """Laps 2-5 are 1 s slow: the driver level ignores them, unless the origin is a
    mu_fallback origin, which uses every clean lap known at t0 (D16)."""
    fit = _fit(adapter.history_at(generate_laps(SyntheticConfig(n_races=3, noise_sd=0.0)), 6)(3))
    level = 90.0

    def lap(n):
        return (n, "C2", n, level + fit.delta["C2"] + fit.d["C2"] * (n - 6) - fit.g * n)

    own = tuple((n, c, a, t + (1.0 if n < 6 else 0.0)) for n, c, a, t in map(lap, range(2, 10)))
    assert mu_hat(fit, own, fallback=False, cfg=CFG) == pytest.approx(level, abs=1e-9)
    assert mu_hat(fit, own, fallback=True, cfg=CFG) > level + 0.1
    on_unknown = tuple((n, "C5", a, t) for n, _, a, t in own)
    assert np.isnan(mu_hat(fit, on_unknown, fallback=False, cfg=CFG))


def test_no_history_or_unknown_compound_gives_nan():
    cfg = SyntheticConfig(n_races=3, noise_sd=0.1)
    data = generate_laps(cfg)
    table = adapter.origin_table(data, ORIGIN_CFG, cfg.race_laps)
    grid = harness.forecast_grid(table, 15)
    model = B2(CFG)
    assert model.fit(adapter.history_at(data, 6)(0)) is None
    assert np.isnan(model.predict(None, grid)).all()
    grid["compound_code"] = grid["compound_code"].copy()
    grid["compound_code"][:15] = "C5"  # the first origin's compound has no history
    out = model.predict(model.fit(adapter.history_at(data, 6)(3)), grid)
    elig = grid["eligible"].astype(bool)
    assert elig[0] and np.isnan(out[:15]).all() and np.isfinite(out[15:][elig[15:]]).all()


# --- L2 for B2 on the synthetic race (scrambled copy) ----------------------------------------


@pytest.fixture
def references(tmp_path):
    csv = tmp_path / "events.csv"
    csv.write_text(
        "season,meeting_key,meeting_name,event_rules,race_laps,hard,medium,soft,source\n"
        "2024,1,Test Grand Prix,,20,C1,C2,C3,https://example.test/nomination\n"
    )
    return load_references(csv)


def _b2_forecasts(db_dir, frame, history):
    acc = Access("dev", db_dir, dev_seasons=DEV)
    try:
        table = origins.origin_table(AsOf(acc), frame, ORIGIN_CFG)
        return harness.run(table, lambda sk: history, [B2(CFG)], 15)
    finally:
        acc.close()


def test_l2_b2_forecasts_ignore_records_known_after_t0(tmp_path, references):
    """B2 with parameters from generator history (C1-C3) forecasts the synthetic race; its
    driver levels come from the own laps read through AsOf at t0. Scrambling every record
    known from driver 1's t0 (540) on leaves that origin's forecasts bit-identical; driver
    2's origin (722) changes, so the scramble reaches the own laps."""
    cfg = SyntheticConfig(n_races=4, noise_sd=0.2)
    history = adapter.history_at(generate_laps(cfg), 6)(cfg.n_races)
    db = _build(tmp_path, rich_api(), references)
    acc = Access("dev", db, dev_seasons=DEV)
    try:
        frame = scoring.origin_frame(acc)
    finally:
        acc.close()
    cut = at(540)
    scrambled = scrambled_copy(db / "dev.duckdb", tmp_path / "scrambled", cut).parent
    grid, full = _b2_forecasts(db, frame, history)
    _, other = _b2_forecasts(scrambled, frame, history)
    before = np.array([t <= cut for t in grid["t0"]])
    assert before.any() and (~before).any() and RACE in set(grid["session_key"].tolist())
    assert np.isfinite(full["B2"][before]).all()
    assert np.array_equal(full["B2"][before], other["B2"][before], equal_nan=True)
    assert not np.array_equal(full["B2"][~before], other["B2"][~before], equal_nan=True)
