"""Walk-forward harness and B0 (M5) on synthetic data: L5 (target lap and tyre age depend
only on the stint start), B0, L2 (forecasts unchanged when future records change) on the
synthetic race, and an end-to-end run with metrics (synthetic data only)."""

from dataclasses import replace

import numpy as np
import pytest
from scramble import scrambled_copy
from test_canonical import DEV, RACE, _build, at, load_references, rich_api

from f1_strategy.data.access import Access
from f1_strategy.forecast import harness, metrics, origins, scoring
from f1_strategy.forecast.baselines import B0
from f1_strategy.forecast.information import AsOf
from f1_strategy.synthetic import adapter
from f1_strategy.synthetic.generator import SyntheticConfig, generate_laps

CFG = origins.OriginConfig(
    min_clean_laps_before_origin=3, first_training_race_lap=6, min_mu_laps=3, max_stint_lap=15
)


class Oracle:
    """Forecasts the generator's noise-free lap times (true parameters)."""

    name, uses_history = "oracle", False

    def __init__(self, truth):
        self.lap = {
            (int(r), int(d), int(n)): t
            for r, d, n, t in zip(
                truth.race_id, truth.driver_id, truth.lap, truth.lap_time, strict=True
            )
        }

    def fit(self, history):
        return None

    def predict(self, fitted, grid):
        keys = zip(grid["session_key"], grid["driver_number"], grid["lap_number"], strict=True)
        return np.array([self.lap.get((int(r), int(d), int(n)), np.nan) for r, d, n in keys])


@pytest.fixture(scope="module")
def synthetic():
    cfg = SyntheticConfig(n_races=10, noise_sd=0.2)
    return cfg, generate_laps(cfg), generate_laps(replace(cfg, noise_sd=0.0))


def test_l5_grid_laps_follow_start_lap_and_initial_age(synthetic):
    cfg, data, _ = synthetic
    table = adapter.origin_table(data, CFG, cfg.race_laps)
    grid = harness.forecast_grid(table, 15)
    for i in range(0, len(table["session_key"]), 7):
        rows = grid["origin_row"] == i
        lap, age = origins.target_laps(table["lap_start"][i], table["tyre_age_at_start"][i], 15)
        assert grid["lap_number"][rows].tolist() == lap.tolist()
        assert grid["tyre_age"][rows].tolist() == age.tolist()


def test_b0_forecasts_the_origin_level_for_eligible_origins_only(synthetic):
    cfg, data, _ = synthetic
    table = adapter.origin_table(data, CFG, cfg.race_laps)
    table["eligible"][::5] = False  # force some ineligible origins
    grid, out = harness.run(table, adapter.history_at(data, 6), [B0()], 15)
    elig = grid["eligible"].astype(bool)
    assert np.all(np.isnan(out["B0"][~elig]))
    assert np.array_equal(out["B0"][elig], grid["b0"][elig].astype(float))


def test_synthetic_history_holds_only_earlier_races(synthetic):
    _, data, _ = synthetic
    at = adapter.history_at(data, 6)
    assert at(0).laps["session_key"].size == 0
    for race in (3, 9):
        h = at(race).laps
        assert set(h["session_key"].tolist()) == set(range(race))
        assert min(h["lap_number"]) >= 6


def test_end_to_end_metrics_on_synthetic_data(synthetic):
    """Harness -> scoring-side join -> metrics. With the true parameters the pooled MAE is the
    noise MAE, sigma * sqrt(2 / pi); persistence (B0) is worse."""
    cfg, data, truth = synthetic
    table = adapter.origin_table(data, CFG, cfg.race_laps)
    grid, out = harness.run(table, adapter.history_at(data, 6), [B0(), Oracle(truth)], 15)
    target = adapter.targets(data, 15)
    g, t = scoring.align(grid, target)
    obs = target["lap_duration"][t].astype(float)
    keep = metrics.common_set(out["B0"][g], out["oracle"][g])
    lap = target["stint_lap"][t].astype(int)[keep]
    mae = {m: metrics.pooled(out[m][g][keep] - obs[keep], lap, h=15)[0] for m in out}
    assert mae["oracle"] == pytest.approx(cfg.noise_sd * np.sqrt(2 / np.pi), rel=0.05)
    assert mae["B0"] > 2 * mae["oracle"]
    races = target["session_key"][t][keep].astype(int)
    diff = metrics.paired_mae_difference(
        np.abs(out["oracle"][g][keep] - obs[keep]),
        np.abs(out["B0"][g][keep] - obs[keep]),
        races,
        200,
        0,
    )
    assert diff["upper"] < 0  # the oracle is better on every resample of races


# --- L2 on the synthetic race (scrambled copy) ------------------------------------------------


@pytest.fixture
def references(tmp_path):
    csv = tmp_path / "events.csv"
    csv.write_text(
        "season,meeting_key,meeting_name,event_rules,race_laps,hard,medium,soft,source\n"
        "2024,1,Test Grand Prix,,20,C1,C2,C3,https://example.test/nomination\n"
    )
    return load_references(csv)


def _forecasts(db_dir, frame):
    acc = Access("dev", db_dir, dev_seasons=DEV)
    try:
        info = AsOf(acc)
        table = origins.origin_table(info, frame, CFG)
        return harness.run(table, harness.real_history_at(info, 6), [B0()], 15)
    finally:
        acc.close()


def test_l2_forecasts_ignore_records_known_after_t0(tmp_path, references):
    """Scrambling every record known from driver 1's t0 (540) on leaves the forecasts of that
    origin bit-identical; driver 2's origin (722), whose past now holds scrambled laps,
    changes, so the scramble is effective."""
    db = _build(tmp_path, rich_api(), references)
    acc = Access("dev", db, dev_seasons=DEV)
    try:
        frame = scoring.origin_frame(acc)
    finally:
        acc.close()
    cut = at(540)
    scrambled = scrambled_copy(db / "dev.duckdb", tmp_path / "scrambled", cut).parent
    grid, full = _forecasts(db, frame)
    _, other = _forecasts(scrambled, frame)
    before = np.array([t <= cut for t in grid["t0"]])
    assert before.any() and (~before).any()
    assert np.array_equal(full["B0"][before], other["B0"][before], equal_nan=True)
    assert not np.array_equal(full["B0"][~before], other["B0"][~before], equal_nan=True)
    assert RACE in set(grid["session_key"].tolist())
