"""T1 origin table (M5) on the synthetic race: leakage tests L1 (origin table unchanged
when built from data truncated at t0), L3 (only the fitted set is read at t0) and L4 (lap
availability and deletion timing respected)."""

import copy
from datetime import timedelta

import pytest
from prefix import truncated_build
from test_canonical import CLEAN, DEV, EPS, RACE, _build, at, load_references, rich_api

from f1_strategy.data.access import Access
from f1_strategy.forecast import origins, scoring
from f1_strategy.forecast.information import AsOf


@pytest.fixture
def references(tmp_path):
    csv = tmp_path / "events.csv"
    csv.write_text(
        "season,meeting_key,meeting_name,event_rules,race_laps,hard,medium,soft,source\n"
        "2024,1,Test Grand Prix,,20,C1,C2,C3,https://example.test/nomination\n"
    )
    return load_references(csv)


@pytest.fixture
def race(tmp_path, references):
    """The synthetic race of test_canonical (rich_api), built once per test."""
    db = _build(tmp_path, rich_api(), references)
    acc = Access("dev", db, dev_seasons=DEV)
    yield acc, db
    acc.close()


CFG = origins.OriginConfig(
    min_clean_laps_before_origin=3, first_training_race_lap=6, min_mu_laps=3, max_stint_lap=15
)
# Retrospective or future quantities that must never be origin features.
FORBIDDEN = {"lap_end", "stint_len", "end_type", "is_final", "dry", "race_eligible", "targets"}


def _frame_rows(acc):
    fr = scoring.origin_frame(acc)
    keys = ("session_key", "driver_number", "stint_number", "t0")
    return list(zip(*(fr[k] for k in keys), strict=True))


def _features(acc, sk, d, k, t0):
    return origins.origin_features(AsOf(acc), int(sk), int(d), int(k), t0, CFG)


def test_frame_lists_the_two_dry_compound_origins(race):
    acc, _ = race
    assert [(d, k, t0) for _, d, k, t0 in _frame_rows(acc)] == [(1, 2, at(540)), (2, 2, at(722))]


def test_origin_features_on_the_synthetic_race(race):
    acc, _ = race
    f = _features(acc, RACE, 2, 2, at(722))
    assert (f["lap_start"], f["compound_code"], f["tyre_age_at_start"], f["new_set"]) == (
        9,
        "C2",
        0,
        True,
    )
    assert f["n_clean_before"] == 6 and f["eligible"] and f["b0_n"] == 3
    assert f["n_mu_laps"] == 2 and f["mu_fallback"]  # laps >= 6 known at t0: 6 and 7
    # L8 (late-race flag from the scheduled distance): 20 scheduled laps, 21 recorded.
    assert (f["race_laps"], f["laps_remaining_at_start"], f["late_origin"]) == (20, 12, True)


def test_l1_origin_features_are_prefix_invariant(race, references, tmp_path):
    """Every column is identical when built from the data as known just after t0."""
    acc, db = race
    for i, (sk, d, k, t0) in enumerate(_frame_rows(acc)):
        trunc = truncated_build(
            db / "dev.duckdb",
            tmp_path / f"t{i}",
            t0 + EPS,
            [RACE],
            allowed_seasons=DEV,
            references=references,
            clean=CLEAN,
        )
        short = Access("dev", trunc.parent, dev_seasons=DEV)
        try:
            assert _features(short, sk, d, k, t0) == _features(acc, sk, d, k, t0)
        finally:
            short.close()


def test_l3_only_the_fitted_set_is_read_at_t0(race):
    acc, _ = race
    t0 = at(722)
    fitted = acc.fitted_set(RACE, 2, 2, t0)
    assert set(fitted) == {"stint_number", "lap_start", "compound", "compound_code",
                           "tyre_age_at_start"}  # fmt: skip
    assert acc.fitted_set(RACE, 2, 2, t0 - EPS) is None  # record known exactly at t0
    # The strict rule still hides the fitted stint and the previous stint's end at t0.
    rows = AsOf(acc).as_of("stints_clean", t0, RACE, 2).project("stint_number, lap_end")
    assert rows.fetchall() == [(1, None)]


def test_l3_fitted_set_rejects_a_later_stint_of_the_driver(race):
    """(a) Stint k + 1 requested at the start of stint k is not known yet."""
    acc, _ = race
    assert acc.fitted_set(RACE, 1, 2, at(0)) is None  # stint 1 starts at 0, stint 2 at 540
    assert acc.fitted_set(RACE, 2, 2, at(540)) is None  # driver 2's stint 2 starts at 722


def test_l3_fitted_set_rejects_any_time_before_t0(race):
    """(b) Stint k requested at any time before its own t0."""
    acc, _ = race
    for d, t0 in ((1, at(540)), (2, at(722))):
        for t in (t0 - EPS, t0 - timedelta(seconds=1), at(0)):
            assert acc.fitted_set(RACE, d, 2, t) is None
        assert acc.fitted_set(RACE, d, 2, t0) is not None


def test_l3_fitted_set_never_returns_another_drivers_stint(race):
    """(c) The record is keyed by driver: at driver 1's t0, driver 2 and 3 have no stint 2
    yet, and at driver 2's t0 driver 1's own (earlier) stint comes back, not driver 2's."""
    acc, _ = race
    assert acc.fitted_set(RACE, 2, 2, at(540)) is None
    assert acc.fitted_set(RACE, 3, 2, at(540)) is None
    assert acc.fitted_set(RACE, 1, 2, at(722))["compound_code"] == "C1"
    assert acc.fitted_set(RACE, 2, 2, at(722))["compound_code"] == "C2"


def test_l3_origin_table_has_no_retrospective_columns(race):
    acc, _ = race
    table = origins.origin_table(AsOf(acc), scoring.origin_frame(acc), CFG)
    assert tuple(table) == origins.COLUMNS
    assert not FORBIDDEN & set(table)


def test_l4_known_laps_respect_availability_and_deletion_times(race):
    acc, _ = race
    info = AsOf(acc)

    def laps(driver, t):
        return [lap[0] for lap in origins.known_clean_laps(info, RACE, driver, t)]

    # The in-lap (8) is classified once lap 9 starts at t0: not known at t0.
    assert max(laps(2, at(722))) == 7
    assert 8 not in laps(2, at(722) + EPS)  # a pit lap, never clean
    # Driver 3 lap 13: deleted from 1260, reinstated from 1380 (their own timestamps).
    assert 13 in laps(3, at(1260))
    assert 13 not in laps(3, at(1260) + EPS)
    assert 13 not in laps(3, at(1380))
    assert 13 in laps(3, at(1380) + EPS)


def test_target_laps_follow_start_lap_and_initial_age():
    lap, age = origins.target_laps(lap_start=9, tyre_age_at_start=2, max_stint_lap=15)
    assert lap.tolist() == list(range(9, 24)) and age.tolist() == list(range(3, 18))


def test_asof_exposes_no_connection(race):
    acc, _ = race
    info = AsOf(acc)
    assert not hasattr(info, "con")
    with pytest.raises(AttributeError):
        info.con = acc.con
    with pytest.raises(ValueError, match="gated"):
        info.reference("laps_clean")


def test_t0_must_be_timezone_aware(race):
    acc, _ = race
    with pytest.raises(ValueError, match="timezone"):
        acc.fitted_set(RACE, 2, 2, at(722).replace(tzinfo=None))


def _with_messages(api, *messages):
    """``api`` with extra race-control messages, cloned from an existing deletion message."""
    api = copy.deepcopy(api)
    key = ("race_control", (("session_key", RACE),))
    template = next(m for m in api[key] if "DELETED" in m["message"])
    extra = [{**template, "date": at(t).isoformat(), "message": m} for t, m in messages]
    api[key] = sorted(api[key] + extra, key=lambda m: m["date"])
    return api


def test_l4_deletion_before_t0_makes_the_origin_ineligible(tmp_path, references):
    """Driver 1 has exactly 3 clean laps known at its t0 (540): laps 2, 3 and 4. Deleting
    lap 3 at 400 drops it to 2 (ineligible); a reinstatement at 480, still before t0,
    restores it. A reinstatement after t0 does not."""
    delete = (400, "CAR 1 (AAA) TIME 1:30.000 DELETED - TRACK LIMITS AT TURN 4 LAP 3 15:06:40")
    cases = {
        "deleted": ([delete], 2, False),
        "reinstated": ([delete, (480, "CAR 1 (AAA) LAP 3 WILL BE REINSTATED")], 3, True),
        "late": ([delete, (600, "CAR 1 (AAA) LAP 3 WILL BE REINSTATED")], 2, False),
    }
    for name, (messages, n, eligible) in cases.items():
        db = _build(tmp_path, _with_messages(rich_api(), *messages), references, name)
        acc = Access("dev", db, dev_seasons=DEV)
        try:
            f = _features(acc, RACE, 1, 2, at(540))
            assert (f["n_clean_before"], f["eligible"]) == (n, eligible), name
            assert f["b0_n"] == n, name
            assert (3 in [lap[0] for lap in f["own_laps"]]) == eligible, name  # B2's mu laps
        finally:
            acc.close()
