"""Season model comparison (season_comparison, docs/protocol_change.md): L2 on a real cut for
the GAM (forecasts of origins with t0 <= cut unchanged when every record known from the cut on
is rewritten). No target is read."""

from datetime import datetime

import numpy as np
import pytest
from scramble import scrambled_copy
from test_dev_data import DB, DB_DIR, DEV, _has_m3

from f1_strategy.data.access import Access
from f1_strategy.forecast import harness, origins, scoring, support
from f1_strategy.forecast.gam import GAM
from f1_strategy.forecast.information import AsOf

# --- L2 on a real cut -------------------------------------------------------------------------

CUT = (9655, 81, 2)  # Qatar 2024 (as in tests/test_forecast_harness_dev.py)
needs_db = pytest.mark.skipif(not _has_m3(), reason="development database with M3 tables not built")


def _run(db_dir, frame):
    cfg = origins.OriginConfig.from_config()
    acc = Access("dev", db_dir, dev_seasons=DEV)
    try:
        info = AsOf(acc)
        table = origins.origin_table(info, frame, cfg)
        ms = [GAM(nominations=support.nominations(info))]
        history_at = harness.real_history_at(info, cfg.first_training_race_lap)
        grid, out = harness.run(table, history_at, ms, cfg.max_stint_lap)
        return grid, out
    finally:
        acc.close()


def _scrambled(tmp_path, t: datetime):
    return scrambled_copy(DB, tmp_path / "scrambled", t).parent


@pytest.fixture(scope="module")
def l2(tmp_path_factory):
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        frame = scoring.origin_frame(acc)
        sched = origins._Schedule(AsOf(acc)).row
    finally:
        acc.close()
    cut_race = sched[CUT[0]]
    nxt = next(sk for sk, r in sched.items() if (r["season"], r["race_index"])
               == (cut_race["season"], cut_race["race_index"] + 1))  # fmt: skip
    keep = np.isin(frame["session_key"].astype(int), [CUT[0], nxt])
    frame = {c: v[keep] for c, v in frame.items()}
    keys = zip(frame["session_key"], frame["driver_number"], frame["stint_number"], strict=True)
    t = dict(zip(keys, frame["t0"], strict=True))[CUT]
    base = _run(DB_DIR, frame)
    other = _run(_scrambled(tmp_path_factory.mktemp("l2"), t), frame)
    return t, nxt, base, other


@pytest.mark.data
@pytest.mark.slow
@needs_db
def test_l2_gam_forecasts_ignore_records_known_after_the_cut(l2):
    t, nxt, (grid, out), (_, other) = l2
    before = np.array([t0 <= t for t0 in grid["t0"]])
    later = grid["session_key"].astype(int) == nxt
    assert np.isfinite(out["GAM"][before]).any()  # not vacuous
    assert np.array_equal(out["GAM"][before], other["GAM"][before], equal_nan=True)
    assert not np.array_equal(out["GAM"][later], other["GAM"][later], equal_nan=True)
