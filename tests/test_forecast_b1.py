"""B1 (M5: B1, support and prior; D15) on synthetic data: the fixed-effects table, the cell
rule, the forecast formula, the prior, and L2 (forecasts unchanged when future records
change) through the reader of the driver's own laps."""

from dataclasses import replace

import numpy as np
import pytest
from scramble import scrambled_copy
from test_canonical import DEV, RACE, _build, at, load_references, rich_api

from f1_strategy.data.access import Access
from f1_strategy.forecast import harness, origins, scoring
from f1_strategy.forecast.b1 import (
    B1,
    MAX_AGE,
    B1Config,
    B1Fit,
    fit_cells,
    nearest_table,
    race_tables,
)
from f1_strategy.forecast.information import AsOf
from f1_strategy.simulation.support import SupportThresholds
from f1_strategy.synthetic import adapter
from f1_strategy.synthetic.generator import SyntheticConfig, generate_laps

TH = SupportThresholds(
    min_stints_per_age=10, min_races_per_age=3, min_circuit_races=1, extrapolation_margin_laps=3
)
CFG = B1Config(reference_age=6, min_stints_per_cell=10, min_races_per_cell=3, support=TH)
ORIGIN_CFG = origins.OriginConfig(
    min_clean_laps_before_origin=3, first_training_race_lap=6, min_mu_laps=3, max_stint_lap=15
)


def test_fit_cells_matches_the_explicit_dummy_regression():
    rng = np.random.default_rng(0)
    n = 400
    group = rng.integers(0, 12, n).astype(str)
    comp = rng.choice(["C1", "C2"], n)
    age = rng.integers(2, 7, n)
    y = rng.normal(90, 1, n)
    cells = fit_cells(group, comp, age, y)
    keys = sorted(cells)
    g_levels = np.unique(group)
    x = np.column_stack(
        [(group == g).astype(float) for g in g_levels]
        + [((comp == c) & (age == a)).astype(float) for c, a in keys[1:]]
    )
    coef = np.linalg.lstsq(x, y, rcond=None)[0][g_levels.size :]
    assert cells[keys[0]] == 0.0
    assert [cells[k] for k in keys[1:]] == pytest.approx(coef.tolist(), abs=1e-9)


def test_nearest_used_age_with_ties_to_the_younger():
    t = nearest_table({3: 3.0, 5: 5.0, 9: 9.0}, (3, 5, 9))
    assert t.size == MAX_AGE
    assert [t[a - 1] for a in (1, 3, 4, 5, 7, 8, 9, 30)] == [3, 3, 3, 5, 5, 9, 9, 9]


@pytest.fixture(scope="module")
def flat():
    """Noise-free generator without a common trend: B1's table is exact on used cells."""
    cfg = SyntheticConfig(n_races=8, noise_sd=0.0, fuel_gain=0.0, track_evolution_gain=0.0)
    data = generate_laps(cfg)
    return cfg, data, adapter.history_at(data, 6)


def test_cell_rule_needs_stints_and_races(flat):
    _, _, history_at = flat
    # Two races: no C-code is supported (3 races needed), so no lap enters the fit (D16).
    assert B1(CFG).fit(history_at(2)) is None
    fit = B1(CFG).fit(history_at(8))
    assert fit.used and all(min(ages) >= 1 for ages in fit.used.values())
    loose = B1(B1Config(6, 1, 1, TH)).fit(history_at(8))
    assert all(set(fit.used[c]) <= set(loose.used[c]) for c in fit.used)


def test_exact_on_used_cells_without_noise_or_trend(flat):
    """Lap time = level + pace(c) + d_c (a - ref): differences of the table are exact, so
    forecasts equal the true lap times wherever the target's and the B0 laps' cells are
    used."""
    cfg, data, history_at = flat
    model = B1(CFG, adapter.nominations(data))
    table = adapter.origin_table(data, ORIGIN_CFG, cfg.race_laps)
    last = {c: v[table["session_key"] == 7] for c, v in table.items()}
    fit = model.fit(history_at(7))
    grid, out = harness.run(last, lambda sk: history_at(7), [model], 15)
    target = adapter.targets(data, 15)
    gi, ti = scoring.align(grid, target)
    used = {(c, a) for c, ages in fit.used.items() for a in ages}

    def b0_used(k):
        return all((c, a) in used for _, c, a, _ in grid["own_laps"][k][-3:])

    ok = np.array(
        [grid["eligible"][k] and (grid["compound_code"][k], grid["tyre_age"][k]) in used
         and b0_used(k) for k in gi]
    )  # fmt: skip
    pred, obs = out["B1"][gi][ok], target["lap_duration"][ti][ok].astype(float)
    assert pred.size > 100
    assert np.abs(pred - obs).max() < 1e-8


def test_forecast_formula_with_b0_laps_on_two_compounds():
    fit = B1Fit(
        table={"C2": np.arange(MAX_AGE) * 0.1, "C3": np.arange(MAX_AGE) * 0.2 - 1.0},
        used={"C2": (1,), "C3": (1,)},
        supported=frozenset({"C2", "C3"}),
        races=(),
    )
    own = ((5, "C3", 10, 0.0), (6, "C2", 1, 0.0), (7, "C2", 2, 0.0))
    grid = {
        "session_key": np.array([1, 1]), "stint_lap": np.array([1, 2]),
        "b0": np.array([90.0, 90.0], dtype=object), "compound_code": np.array(["C3", "C3"]),
        "tyre_age": np.array([1, 2]), "own_laps": origins.object_column([own, own]),
    }  # fmt: skip
    old = np.mean([0.2 * 9 - 1.0, 0.1 * 0, 0.1 * 1])
    expect = [90.0 + (0.2 * 0 - 1.0) - old, 90.0 + (0.2 * 1 - 1.0) - old]
    assert B1(CFG).predict(fit, grid) == pytest.approx(expect)


def test_unsupported_compound_takes_the_prior_table(flat):
    """C4 without history, nominated SOFT; earlier races nominate C1-C3 (SOFT C3, adjacent):
    C4 uses C3's table. An unsupported C-code with history never uses its own cells."""
    _, data, history_at = flat
    noms = {**adapter.nominations(data), 7: {"HARD": "C2", "MEDIUM": "C3", "SOFT": "C4"}}
    fit = B1(CFG, noms).fit(history_at(7))
    tables = race_tables(fit, 7, noms)
    assert tables["C4"] == pytest.approx(fit.table["C3"], abs=1e-12)  # mean of equal tables
    narrowed = replace(fit, supported=frozenset({"C1", "C2"}))
    assert "C3" not in race_tables(narrowed, 7, adapter.nominations(data))


@pytest.fixture
def references(tmp_path):
    csv = tmp_path / "events.csv"
    csv.write_text(
        "season,meeting_key,meeting_name,event_rules,race_laps,hard,medium,soft,source\n"
        "2024,1,Test Grand Prix,,20,C1,C2,C3,https://example.test/nomination\n"
    )
    return load_references(csv)


def _b1_forecasts(db_dir, frame, history):
    acc = Access("dev", db_dir, dev_seasons=DEV)
    try:
        table = origins.origin_table(AsOf(acc), frame, ORIGIN_CFG)
        return harness.run(table, lambda sk: history, [B1(B1Config(6, 1, 1, TH))], 15)
    finally:
        acc.close()


def test_l2_b1_forecasts_ignore_records_known_after_t0(tmp_path, references):
    """B1 with a table from generator history (C1-C3) forecasts the synthetic race from B0
    and the own laps read through AsOf at t0. Scrambling every record known from driver 1's
    t0 (540) on leaves that origin's forecasts bit-identical; driver 2's origin (722)
    changes."""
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
    grid, full = _b1_forecasts(db, frame, history)
    _, other = _b1_forecasts(scrambled, frame, history)
    before = np.array([t <= cut for t in grid["t0"]])
    assert before.any() and (~before).any() and RACE in set(grid["session_key"].tolist())
    assert np.isfinite(full["B1"][before]).all()
    assert np.array_equal(full["B1"][before], other["B1"][before], equal_nan=True)
    assert not np.array_equal(full["B1"][~before], other["B1"][~before], equal_nan=True)
