"""M6-S11 feature columns (D33 and its implementation notes): pure rules on fabricated
values, and on the development database L1 on every new column (including a session that
ends after the cutoff), L4-style timing for F5, the training-row as-of rule, and L7 and L14b
for the F2 gate. Feature values are never compared with lap times or any target. L12 (team
lineage) is covered by the s10 tests (``tests/test_forecast_team.py``); F3 computes nothing."""

import shutil
from datetime import UTC, datetime, timedelta

import duckdb
import numpy as np
import pytest
from prefix import truncated_build
from scramble import scrambled_copy
from test_dev_data import DB, DB_DIR, DEV, _has_m3

from f1_strategy.data.access import Access
from f1_strategy.forecast import features as ft
from f1_strategy.forecast import harness, scoring
from f1_strategy.forecast.information import AsOf

EPS = timedelta(microseconds=1)
CFG = ft.FeatureConfig.from_config()
RACE, MEETING = 9523, 1236  # Monaco 2024: a standard weekend (FP1-3, qualifying, race)
WEEKEND = [9516, 9517, 9518, 9519, 9523]
QUALI = 9519
FAR = datetime(2100, 1, 1, tzinfo=UTC)
needs_db = pytest.mark.skipif(not _has_m3(), reason="development database with M3 tables not built")


# --- pure rules -------------------------------------------------------------------------------


def test_training_checkpoint_is_the_stint_start_and_the_race_start_for_stint_1():
    rs, out = datetime(2024, 5, 26, 13, tzinfo=UTC), datetime(2024, 5, 26, 14, tzinfo=UTC)
    assert ft.training_checkpoint(1, rs, out) == rs
    assert ft.training_checkpoint(2, rs, out) == out
    assert ft.training_checkpoint(3, rs, None) is None


@pytest.mark.parametrize(
    ("raw", "seconds", "kind"),
    [("1.234", 1.234, "seconds"), ('"+1 LAP"', None, "lapped"), ("null", None, "leader"),
     (None, None, "none")],
)  # fmt: skip
def test_gap_kind(raw, seconds, kind):
    assert ft.gap_kind(raw, seconds) == kind


def test_edition_pairs_need_one_race_per_season_and_two_seasons():
    circuit = {1: (10, 2023), 2: (10, 2024), 3: (11, 2023), 4: (11, 2024), 5: (11, 2024),
               6: (12, 2023)}  # fmt: skip
    params = {sk: {"g": float(sk), "d:C3": 0.1 * sk} for sk in circuit}
    a, b = ft.edition_pairs(params, circuit, "g")
    assert a.tolist() == [1.0] and b.tolist() == [2.0]  # circuit 11 has two 2024 races
    assert ft.edition_pairs({1: params[1], 3: params[3]}, circuit, "g")[0].size == 0


def test_gate_needs_min_pairs_then_a_positive_bootstrap_quantile():
    rng = np.random.default_rng(1000)
    theta = rng.normal(0, 0.05, 12)
    a, b = theta + rng.normal(0, 0.001, 12), theta + rng.normal(0, 0.001, 12)
    assert ft.gate_open(a, b, 10, np.random.default_rng(0))["open"]
    few = ft.gate_open(a[:9], b[:9], 10, np.random.default_rng(0))
    assert not few["open"] and few["q05"] is None and few["pairs"] == 9
    null = ft.gate_open(rng.normal(0, 0.05, 12), rng.normal(0, 0.05, 12), 10,
                        np.random.default_rng(0))  # fmt: skip
    assert null["pairs"] == 12 and null["q05"] is not None


# --- development database ---------------------------------------------------------------------


def _frame():
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        return scoring.origin_frame(acc)
    finally:
        acc.close()


def _origins(sk):
    f = _frame()
    rows = [(f["t0"][i], int(f["driver_number"][i]), int(f["stint_number"][i]))
            for i in range(len(f["t0"])) if int(f["session_key"][i]) == sk]  # fmt: skip
    return sorted(rows)


def _features(info, d, k, t, code):
    wk = ft.weekends(info)[MEETING]
    return {
        **ft.f1(info, RACE, d, k, t),
        **ft.f4(info, RACE, t, CFG),
        **ft.f5(info, RACE, d, t, CFG),
        **ft.f6(info, wk, d, code, t, CFG),
    }


@pytest.mark.data
@needs_db
def test_l1_every_new_column_from_data_truncated_at_t0(tmp_path):
    """First and last origin of the race: F1, F4, F5 and F6 from the weekend's data as known
    just after t0 equal those from the full database."""
    rows = _origins(RACE)
    for t0, d, k in (rows[0], rows[-1]):
        trunc = truncated_build(DB, tmp_path / f"{d}_{k}", t0 + EPS, WEEKEND, allowed_seasons=DEV)
        full = Access("dev", DB_DIR, dev_seasons=DEV)
        short = Access("dev", trunc.parent, dev_seasons=DEV)
        try:
            code = AsOf(full).fitted_set(RACE, d, k, t0)["compound_code"]
            got = _features(AsOf(short), d, k, t0, code)
            assert got == _features(AsOf(full), d, k, t0, code), (d, k)
            assert got["track_temperature"] is not None and got["quali_gap"] is not None
        finally:
            full.close()
            short.close()


@pytest.mark.data
@needs_db
def test_l1_f6_with_a_session_ending_after_the_cutoff(tmp_path):
    """During qualifying (it ends after t): no qualifying gap, in the full and the truncated
    database alike; the practice sessions that ended before t still count; after qualifying
    ends the gap exists (the gate is effective)."""
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    info = AsOf(acc)
    end = dict(info.reference("sessions").project("session_key, date_end").fetchall())[QUALI]
    t = end - timedelta(minutes=30)
    wk = ft.weekends(info)[MEETING]
    trunc = truncated_build(DB, tmp_path / "quali", t, WEEKEND, allowed_seasons=DEV)
    short = Access("dev", trunc.parent, dev_seasons=DEV)
    try:
        drivers = sorted({d for _, d, _ in _origins(RACE)})
        slopes = 0
        for d in drivers:
            for code in ("C3", "C4", "C5"):
                full_v = ft.f6(info, wk, d, code, t, CFG)
                assert full_v == ft.f6(AsOf(short), ft.weekends(AsOf(short))[MEETING], d, code,
                                       t, CFG)  # fmt: skip
                assert full_v["quali_gap"] is None
                slopes += full_v["long_run_slope"] is not None
        assert slopes > 0
        assert any(ft.f6(info, wk, d, "C4", end + EPS, CFG)["quali_gap"] is not None
                   for d in drivers)  # fmt: skip
    finally:
        acc.close()
        short.close()


@pytest.mark.data
@needs_db
def test_l4_f5_records_from_t0_on_never_enter(tmp_path):
    """Interval and position records dated at or after t0 (available_at = date) are rewritten:
    F5 at t0 is unchanged; ten minutes later the rewritten records are seen."""
    t0, d, _ = _origins(RACE)[len(_origins(RACE)) // 2]
    copy = tmp_path / "dev.duckdb"
    shutil.copyfile(DB, copy)
    con = duckdb.connect(str(copy))
    con.execute("UPDATE raw_intervals SET interval = '999.0' WHERE session_key = ? AND date >= ?",
                [RACE, t0])  # fmt: skip
    con.execute("UPDATE raw_position SET position = 99 WHERE session_key = ? AND date >= ?",
                [RACE, t0])  # fmt: skip
    con.close()
    full = Access("dev", DB_DIR, dev_seasons=DEV)
    rewritten = Access("dev", tmp_path, dev_seasons=DEV)
    try:
        before = ft.f5(AsOf(full), RACE, d, t0, CFG)
        assert ft.f5(AsOf(rewritten), RACE, d, t0, CFG) == before
        later = ft.f5(AsOf(rewritten), RACE, d, t0 + timedelta(minutes=10), CFG)
        assert later["gap_ahead_s"] == 999.0 or later["position_change"] is not None
        assert later != ft.f5(AsOf(full), RACE, d, t0 + timedelta(minutes=10), CFG)
    finally:
        full.close()
        rewritten.close()


@pytest.mark.data
@needs_db
def test_training_row_checkpoints():
    """Stint k >= 2: the out-lap start, equal to the scoring frame's t0 where the stint is an
    origin; stint 1: the race start. F1's fitted set is known at the out-lap start."""
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        info = AsOf(acc)
        rs = info.race_start(RACE)
        starts = ft.stint_starts(info, RACE, FAR)
        origin_t0 = {(d, k): t0 for t0, d, k in _origins(RACE)}
        assert origin_t0 and all(starts[key] == t0 for key, t0 in origin_t0.items())
        for (d, k), s in starts.items():
            assert ft.training_checkpoint(k, rs, s) == (rs if k == 1 else s)
            if s is not None:
                assert ft.f1(info, RACE, d, k, s)["tyre_age_at_start"] is not None, (d, k)
        stint1 = [key for key in starts if key[1] == 1]
        assert stint1 and all(ft.f1(info, RACE, d, 1, rs)["new_set"] is None for d, _ in stint1)
    finally:
        acc.close()


@pytest.mark.data
@needs_db
def test_l7_f2_history_holds_only_earlier_races():
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        info = AsOf(acc)
        rs = info.race_start(RACE)
        out = ft.f2_gate(info, rs, CFG)
        assert RACE not in out["history_races"] and out["history_races"]
        assert all(info.race_start(sk) < rs for sk in out["history_races"])
        assert set(out["fitted_races"]) <= set(out["history_races"])
    finally:
        acc.close()


@pytest.mark.data
@needs_db
def test_l14b_f2_unchanged_when_records_from_the_race_start_on_are_rewritten(tmp_path):
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    info = AsOf(acc)
    rs = info.race_start(RACE)
    scrambled = scrambled_copy(DB, tmp_path / "scrambled", rs).parent
    acc2 = Access("dev", scrambled, dev_seasons=DEV)
    try:
        assert ft.f2_gate(AsOf(acc2), rs, CFG) == ft.f2_gate(info, rs, CFG)
        later = rs + timedelta(days=60)
        params = [ft.race_parameters(harness.history(i, later, CFG.first_training_race_lap).laps,
                                     CFG) for i in (info, AsOf(acc2))]  # fmt: skip
        assert params[0] != params[1]  # the rewrite is effective after the race start
    finally:
        acc.close()
        acc2.close()
