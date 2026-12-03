"""Walk-forward harness with B0, B1 and B2 (M5) on the development database: execution,
determinism, L2 (forecasts unchanged when future records change) and L7 (history holds only
earlier races).

Execution and leakage only. These tests never read targets or outcomes and compute no
error, MAE or coverage on real data (that happens only in the first real 2024 evaluation
run)."""

import numpy as np
import pytest
from scramble import scrambled_copy
from test_dev_data import DB, DB_DIR, DEV, _has_m3

from f1_strategy.data.access import Access
from f1_strategy.forecast import harness, origins, scoring, support
from f1_strategy.forecast.b1 import B1
from f1_strategy.forecast.b2 import B2, race_parameters
from f1_strategy.forecast.baselines import B0
from f1_strategy.forecast.information import AsOf

pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not _has_m3(), reason="development database with M3 tables not built"),
]
# L2 cuts: an origin's t0 in Austria 2023 (deletions), Melbourne 2023 (red-flag pit passages
# around a shifted boundary) and Qatar 2024 (late in the season). Stint numbers count tyre sets
# (tyre-passage erratum): the first two were stints 3 before it, at the same out-laps.
L2_CUTS = [(9118, 44, 2), (7787, 20, 2), (9655, 81, 2)]
MODELS = ("B0", "B1", "B2")
# Melbourne 2023 is race 3: B1 and B2 have fewer than 3 training races (no supported C-code)
# and no forecast before the cut, so that cut tests B0 only.
NO_FORECAST_BEFORE = {(7787, 20, 2): {"B1", "B2"}}


def _frame():
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        return scoring.origin_frame(acc)
    finally:
        acc.close()


def _run(db_dir, frame):
    cfg = origins.OriginConfig.from_config()
    acc = Access("dev", db_dir, dev_seasons=DEV)
    try:
        info = AsOf(acc)
        table = origins.origin_table(info, frame, cfg)
        noms = support.nominations(info)
        return harness.run(
            table,
            harness.real_history_at(info, cfg.first_training_race_lap),
            [B0(), B1(nominations=noms), B2(nominations=noms)],
            cfg.max_stint_lap,
        )
    finally:
        acc.close()


@pytest.fixture(scope="module")
def full():
    frame = _frame()
    return frame, *_run(DB_DIR, frame)


def test_forecasts_exist_exactly_for_eligible_origins(full):
    _, grid, out = full
    elig = grid["eligible"].astype(bool)
    assert np.isfinite(out["B0"][elig]).all() and np.isnan(out["B0"][~elig]).all()
    keys = zip(grid["session_key"], grid["driver_number"], grid["stint_number"], strict=True)
    eligible_origins = {k for k, e in zip(keys, elig, strict=True) if e}
    assert elig.sum() == 15 * len(eligible_origins)


def test_b2_forecasts_in_2023_races_with_a_single_c5_lap_in_history(full):
    """A single C5 lap in history made the B2 fit rank-deficient in these races before
    unsupported C-codes left the fit (D16). The fit now exists and B2 forecasts every
    eligible origin, except those whose target or own laps are on a C-code with no value
    (unsupported and no prior); those stay NaN. Forecasts only: no target is read."""
    _, grid, out = full
    cfg = origins.OriginConfig.from_config()
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        info = AsOf(acc)
        model = B2(nominations=support.nominations(info))
        for sk in (9078, 9094, 9102, 9110):
            fit = model.fit(harness.history(info, info.race_start(sk), cfg.first_training_race_lap))
            assert fit is not None, sk
            valued = set(race_parameters(fit, sk, model.nominations).d)
            rows = np.flatnonzero(grid["eligible"].astype(bool) & (grid["session_key"] == sk))
            ok = np.array(
                [grid["compound_code"][k] in valued
                 and {lap[1] for lap in grid["own_laps"][k]} <= valued for k in rows]
            )  # fmt: skip
            assert ok.any(), sk
            assert np.isfinite(out["B2"][rows[ok]]).all(), sk
            assert np.isnan(out["B2"][rows[~ok]]).all(), sk
    finally:
        acc.close()


def test_harness_is_deterministic(full):
    frame, grid, out = full
    grid2, out2 = _run(DB_DIR, frame)
    assert all(np.array_equal(grid[c], grid2[c]) for c in grid)
    assert all(np.array_equal(out[m], out2[m], equal_nan=True) for m in MODELS)


@pytest.mark.parametrize("cut", L2_CUTS)
def test_l2_forecasts_ignore_records_known_after_t0(full, tmp_path, cut):
    """Every derived record known from an origin's t0 on is rewritten in a copy of the
    database: forecasts of all origins with t0 <= cut (this race and all earlier races) stay
    bit-identical; some later forecast changes, so the scramble is effective."""
    frame, grid, out = full
    keys = zip(frame["session_key"], frame["driver_number"], frame["stint_number"], strict=True)
    t = dict(zip(keys, frame["t0"], strict=True))[cut]
    scrambled = scrambled_copy(DB, tmp_path / "scrambled", t).parent
    _, other = _run(scrambled, frame)
    before = np.array([t0 <= t for t0 in grid["t0"]])
    for m in MODELS:
        has = np.isfinite(out[m][before]).any()
        assert has != (m in NO_FORECAST_BEFORE.get(cut, set())), m  # the check is not vacuous
        assert np.array_equal(out[m][before], other[m][before], equal_nan=True), m
        assert not np.array_equal(out[m][~before], other[m][~before], equal_nan=True), m


def test_l7_history_holds_only_earlier_dry_races():
    """History at a race start: laps of earlier dry races only, every row known before the
    start, race laps >= 6, and every earlier dry race with such laps included."""
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        info = AsOf(acc)
        races = acc.con.sql(
            "SELECT s.session_key, s.date_start, e.dry FROM stg_sessions s "
            "JOIN race_eligibility e USING (session_key) ORDER BY s.date_start"
        ).fetchall()
        with_laps = {r[0] for r in acc.con.sql(
            "SELECT DISTINCT session_key FROM laps_clean WHERE session_name = 'Race' "
            "AND base_reason IS NULL AND lap_number >= 6").fetchall()}  # fmt: skip
        first = harness.history(info, races[0][1], 6)
        assert first.laps["session_key"].size == 0
        for sk, start, _ in [races[1], races[len(races) // 2], races[-1]]:
            h = harness.history(info, start, 6).laps
            earlier_dry = {k for k, s, dry in races if s < start and dry} & with_laps
            assert set(h["session_key"].tolist()) == earlier_dry and sk not in earlier_dry
            assert all(a < start for a in h["available_at"])
            assert min(h["lap_number"]) >= 6
    finally:
        acc.close()
