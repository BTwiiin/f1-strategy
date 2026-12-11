"""Season run: the S10 pit-loss error rows on a synthetic input, and the access role per season
(a holdout season opens nothing unless HEAD is the freeze tag)."""

import numpy as np
import pytest

from f1_strategy import runtime
from f1_strategy.data.access import AccessError
from f1_strategy.season_pit_loss import error_rows, summary


def _est(level, value, used, naive):
    return {"level": level, "value": value, "stops_used": used, "naive": naive}


def test_pit_loss_error_rows_follow_the_s10_definition():
    races = [1, 2, 3, 4]
    est = {1: _est("circuit", 22.0, 3, 23.0), 2: _est("global", 23.0, 40, 23.0),
           3: _est("circuit", 20.0, 9, 23.0), 4: _est("circuit", 21.0, 9, 23.0)}  # fmt: skip
    circuits = {1: 10, 2: 11, 3: 12, 4: 13}
    dry = {1: True, 2: True, 3: False, 4: True}
    # Race 1: 5 usable stops (one NaN dropped); race 2: 6; race 3 is wet; race 4: 4 stops.
    stop_race = np.array([1] * 6 + [2] * 6 + [3] * 6 + [4] * 4)
    loss = np.array([20.0, 21.0, 22.0, 24.0, 30.0, np.nan, *[25.0] * 6, *[20.0] * 6, *[21.0] * 4])
    rows, not_scored = error_rows(races, est, circuits, dry, stop_race, loss, min_stops=5)
    assert not_scored == [{"session_key": 3, "reason": "not a dry race"},
                          {"session_key": 4, "reason": "4 usable own stops"}]  # fmt: skip
    r1, r2 = rows
    # Error = estimate - median of the race's own usable stops; naive beside it.
    assert (r1["own_stops"], r1["own_median"], r1["error"], r1["naive_error"]) == (
        5, 22.0, 0.0, 1.0)  # fmt: skip
    assert r1["path"] == "circuit" and r1["few_circuit_stops"]  # 3 earlier stops < 5
    assert (r2["path"], r2["error"], r2["naive_error"], r2["few_circuit_stops"]) == (
        "global", -2.0, -2.0, False)  # fmt: skip
    s = summary(rows)
    assert s["circuit"]["d14"]["races"] == 1 and s["global"]["d14"]["mae"] == 2.0
    assert s["all"]["d14"] == {"races": 2, "mean": -1.0, "median": -1.0, "mae": 1.0}
    assert s["circuit_at_least_min_earlier_stops"]["d14"] == {"races": 0}


def test_roles():
    assert runtime.role(2024) == "dev" and runtime.role(2025) == "holdout"
    with pytest.raises(ValueError):
        runtime.role(2023)  # burn-in: history only


def test_holdout_access_needs_the_freeze_tag(monkeypatch, tmp_path):
    """Checked before any database is opened. The repository is an empty directory, so the
    result does not depend on the real repository's tag or tree state."""
    monkeypatch.setattr(runtime, "REPO", tmp_path)  # not a git repository: no freeze tag
    monkeypatch.setattr(runtime, "DB_DIR", tmp_path)  # nothing to open there either
    with pytest.raises(AccessError):
        runtime.access(2025)
