"""M6-S2 non-dry split and M6-S3 extreme-error detector (D28, D29) on constructed data, and
the L11 placement of the M6 diagnostics."""

import copy
from pathlib import Path

import numpy as np
import pytest

from f1_strategy import m6_diagnostics
from f1_strategy.baseline_run import _update_summary


def _origin(race, driver, stint, lap_start, updated):
    status = {"g": "updated" if updated else "tau2_races"}
    return {"key": [race, driver, stint], "lap_start": lap_start, "status": status}


@pytest.fixture
def s2_case():
    log = [
        _origin(1, 1, 2, 20, True),
        _origin(1, 2, 2, 22, False),
        _origin(1, 3, 2, 10, False),
        _origin(2, 1, 2, 30, True),  # non-dry race 2
    ]
    dry = {0: True, 1: True, 2: False}
    scored = {(1, 1, 2), (1, 2, 2)}
    m5 = {
        "updates_all_eligible": _update_summary(log),
        "updates_scored": _update_summary([o for o in log if tuple(o["key"]) in scored]),
    }
    hist = {1: [0], 2: [0, 1]}
    return log, dry, scored, m5, hist


def test_nondry_split_passes_and_splits(s2_case):
    res = m6_diagnostics.nondry_split(*s2_case, _update_summary)
    assert all(c["pass"] for c in res["checks"].values())
    assert res["origins"] == {"all": 4, "dry": 3, "nondry": 1, "scored": 2}
    assert res["nondry_races"] == [2]
    assert res["summary_dry"]["by_start_band"]["1-15"]["origins"] == 1


def test_nondry_split_fails_each_expectation(s2_case):
    log, dry, scored, m5, hist = s2_case
    bad = m6_diagnostics.nondry_split(log, dry, scored | {(2, 1, 2)}, m5, hist, _update_summary)
    assert not bad["checks"]["nondry_only_in_all_eligible"]["pass"]
    assert not bad["checks"]["scored_block_unchanged"]["pass"]
    bad = m6_diagnostics.nondry_split(log, dry, scored, m5, {1: [0, 2]}, _update_summary)
    assert not bad["checks"]["no_nondry_race_in_history"]["pass"]
    m5b = copy.deepcopy(m5)
    m5b["updates_scored"]["origins_any_update"] += 1
    bad = m6_diagnostics.nondry_split(log, dry, scored, m5b, hist, _update_summary)
    assert not bad["checks"]["scored_block_unchanged"]["pass"]


CFG = {"top_k": 3, "robust_z_scale": 1.4826, "b2_lap_error_threshold_s": 5.0, "max_stint_lap": 15}


def test_robust_z_known_answer():
    z = m6_diagnostics.robust_z(np.array([1.0, 2.0, 3.0, 4.0, 100.0]), 1.4826)
    assert z[2] == 0.0
    assert z[4] == pytest.approx(97.0 / 1.4826)


def test_injected_target_is_listed_and_inputs_unchanged():
    rng = np.random.default_rng(0)
    keys = np.array([(1, d, 2) for d in range(12) for _ in range(5)])
    lap = np.tile(np.arange(2, 7), 12)
    obs = 90.0 + rng.normal(0, 0.3, len(lap))
    b2 = obs + rng.normal(0, 0.5, len(lap))
    b2[17] += 15.0  # origin (1, 3, 2)
    inputs = (keys.copy(), lap.copy(), obs.copy(), b2.copy())
    res = m6_diagnostics.extreme_errors(keys, lap, obs, {"B2": b2}, CFG)
    top = res["models"]["B2"]
    assert top[0]["key"] == [1, 3, 2] and top[0]["robust_z"] > 5 and len(top) == 3
    assert [e["key"] for e in res["b2_laps"]] == [[1, 3, 2]]
    for a, b in zip(inputs, (keys, lap, obs, b2), strict=True):
        assert np.array_equal(a, b)
    assert set(res) == {"models", "b2_laps"}  # lists only, no metric


def test_targets_beyond_max_stint_lap_are_ignored():
    keys = np.array([(1, 1, 2), (1, 1, 2), (1, 2, 2)])
    mae = m6_diagnostics.per_origin_mae(keys, np.array([2, 16, 2]), np.array([1.0, 9.0, -2.0]), 15)
    assert mae == {(1, 1, 2): (1.0, 1), (1, 2, 2): (2.0, 1)}


def test_l11_forecast_modules_do_not_import_m6_diagnostics():
    forecast = Path(m6_diagnostics.__file__).parent / "forecast"
    for p in forecast.glob("*.py"):
        assert "m6_" not in p.read_text(), p.name
