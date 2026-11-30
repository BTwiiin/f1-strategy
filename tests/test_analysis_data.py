"""M4 extraction checks on the local development database. Skipped when it is absent."""

import numpy as np
import pytest
from test_dev_data import _has_m3

pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not _has_m3(), reason="development database with M3 tables not built"),
]


@pytest.fixture(scope="module")
def acc():
    from f1_strategy.analysis import load

    a = load.open_dev()
    yield a
    a.close()


def test_one_row_per_race_stint_and_lap(acc):
    from f1_strategy.analysis import load

    stints = load.stints(acc)
    keys = set(
        zip(stints["session_key"], stints["driver_number"], stints["stint_number"], strict=True)
    )
    assert len(keys) == stints["session_key"].size
    laps = load.race_laps(acc)
    keys = set(zip(laps["session_key"], laps["driver_number"], laps["lap_number"], strict=True))
    assert len(keys) == laps["session_key"].size
    n_clean = acc.con.sql(
        "SELECT count(*) FROM laps_final WHERE session_name = 'Race' AND exclusion_reason IS NULL"
    ).fetchall()[0][0]
    assert laps["clean"].sum() == n_clean


def test_laps_remaining_uses_only_the_scheduled_distance(acc):
    from f1_strategy.analysis import load

    s = load.stints(acc)
    assert np.array_equal(
        s["laps_remaining_at_start"], s["scheduled_race_laps"] - s["lap_start"] + 1
    )
    # Races shortened by a red flag still count laps remaining from the scheduled distance.
    short = s["race_laps_completed"] < s["scheduled_race_laps"]
    assert short.any()
    assert np.all(
        s["laps_remaining_at_start"][short]
        > s["race_laps_completed"][short] - s["lap_start"][short] + 1
    )


def test_dev_access_only(acc):
    seasons = {r[0] for r in acc.con.sql("SELECT DISTINCT season FROM eda_stints").fetchall()}
    assert seasons <= {2023, 2024}
