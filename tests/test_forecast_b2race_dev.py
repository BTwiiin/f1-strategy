"""L6 for B2 + race on the development database (D12, D18): at three 2024 cuts, every record
known from the cut origin's t0 on is rewritten (laps, stints, deletions, race flags, pit
stops; tests/sql/scramble_after.sql) in a copy of the database. In the cut's race, the
B2 + race forecasts, update statuses and updated values of every origin with t0 <= cut stay
bit-identical, and some later origin changes. A cut counts only if the update fired: at
least one parameter is updated at the cut origin.

Forecasts only: no target is read and no error is computed. Slow: B2 + race fits every past
race of the window with its bootstrap."""

import numpy as np
import pytest
from scramble import scrambled_copy
from test_dev_data import DB, DB_DIR, DEV, _has_m3
from test_forecast_harness_dev import _frame

from f1_strategy.data.access import Access
from f1_strategy.forecast import harness, origins, support
from f1_strategy.forecast.b2race import B2Race, real_race_laps
from f1_strategy.forecast.information import AsOf

pytestmark = [
    pytest.mark.data,
    pytest.mark.slow,
    pytest.mark.skipif(not _has_m3(), reason="development database with M3 tables not built"),
]
# Origins whose current-race update fires with the [race_update] settings (2024 races).
# 9662/55/2 (lap 26) replaces 9662/30/3 (lap 25), a pit passage on the same set since the
# tyre-passage erratum; the set's head, 9662/30/2, gets no update.
L6_CUTS = [(9590, 18, 2), (9617, 4, 2), (9662, 55, 2)]
KEY = ("session_key", "driver_number", "stint_number")


@pytest.fixture(scope="module")
def frame():
    return _frame()


def _run(db_dir, frame, session_key):
    cfg = origins.OriginConfig.from_config()
    acc = Access("dev", db_dir, dev_seasons=DEV)
    try:
        info = AsOf(acc)
        m = frame["session_key"] == session_key
        table = origins.origin_table(info, {c: v[m] for c, v in frame.items()}, cfg)
        model = B2Race(
            real_race_laps(info, cfg.first_training_race_lap),
            nominations=support.nominations(info),
        )
        history_at = harness.real_history_at(info, cfg.first_training_race_lap)
        grid, out = harness.run(table, history_at, [model], cfg.max_stint_lap)
        updates = {
            (int(u["session_key"]), int(u["driver_number"]), int(u["stint_number"])): u
            for u in model.updates
        }
        return grid, out["B2_race"], updates
    finally:
        acc.close()


@pytest.mark.parametrize("cut", L6_CUTS)
def test_l6_current_race_update_ignores_records_known_after_t0(frame, tmp_path, cut):
    keys = zip(*(frame[c] for c in KEY), strict=True)
    t0 = dict(zip(keys, frame["t0"], strict=True))
    t = t0[cut]
    grid, full, upd = _run(DB_DIR, frame, cut[0])
    assert "updated" in upd[cut]["status"].values(), upd[cut]["status"]  # the cut counts

    scrambled = scrambled_copy(DB, tmp_path / "scrambled", t).parent
    grid2, other, upd2 = _run(scrambled, frame, cut[0])
    assert all(np.array_equal(grid[c], grid2[c]) for c in KEY + ("stint_lap",))
    before = np.array([x <= t for x in grid["t0"]])
    assert before.any() and (~before).any()
    assert np.array_equal(full[before], other[before], equal_nan=True)
    for k in (k for k in upd if t0[k] <= t):
        assert upd[k]["status"] == upd2[k]["status"], k
        assert upd[k]["values"] == upd2[k]["values"], k
    assert not np.array_equal(full[~before], other[~before], equal_nan=True)
