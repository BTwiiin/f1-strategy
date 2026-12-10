"""M3 canonical tables on a synthetic race with known answers (docs/evaluation.md, Lap
classification; docs/data_quality.md)."""

import copy
from datetime import UTC, datetime, timedelta

import pytest
from prefix import truncated_build, views
from test_data import DATA_CFG, FakeFetch, make_client

from f1_strategy.data import build as build_mod
from f1_strategy.data.access import Access
from f1_strategy.data.canonical import CleanConfig, load_references, status_intervals
from f1_strategy.data.ingest import ingest
from f1_strategy.forecast import scoring

DEV = [2023, 2024]
T0 = datetime(2024, 3, 2, 15, 0, tzinfo=UTC)
RACE = 10
CLEAN = CleanConfig.from_config(outlier_min_reference_laps=3)
EPS = timedelta(microseconds=1)


def at(s: float) -> datetime:
    return T0 + timedelta(seconds=s)


def ts(s: float) -> str:
    return at(s).isoformat()


# Timeline (seconds from the race start; driver 1 leads, laps of 90 s unless stated):
#   VSC 912 -> "VSC ending" 996 -> TRACK CLEAR 1011       driver-1 laps 11-12 neutralised
#   double yellow sector 3: 1272-1284; single yellow sector 5: 1360-1370
#   "SC in this lap" without a safety car at 1452 -> unknown until TRACK CLEAR 1536
#   driver 3 switches to intermediates on lap 19 (start 1644): later laps are wet
#   chequered flag 1801.234 = end of driver-1 lap 20; lap 21 starts in the finished state
PIT_OUT = {(1, 7), (2, 9), (3, 19)}


def rich_api() -> dict:
    base = {"session_key": RACE, "meeting_key": 1}
    laps = []
    offsets = {1: 0.0, 2: 2.0, 3: 4.0}
    special = {(3, 4): 110.0, (1, 14): 91.234, (1, 21): 120.0}
    for d, n_laps in ((1, 21), (2, 20), (3, 20)):
        t = offsets[d]
        for n in range(1, n_laps + 1):
            dur = special.get((d, n), 90.0)
            laps.append(
                {
                    **base,
                    "driver_number": d,
                    "lap_number": n,
                    "date_start": ts(t),
                    "lap_duration": dur,
                    "duration_sector_1": round(dur * 0.3, 3),
                    "duration_sector_2": round(dur * 0.3, 3),
                    "duration_sector_3": round(dur - 2 * round(dur * 0.3, 3), 3),
                    "is_pit_out_lap": (d, n) in PIT_OUT,
                }
            )
            t += dur

    def stint(d, k, start, end, compound, age):
        return {
            **base,
            "driver_number": d,
            "stint_number": k,
            "lap_start": start,
            "lap_end": end,
            "compound": compound,
            "tyre_age_at_start": age,
        }

    def rc(s, message, flag=None, scope=None, sector=None, lap=None):
        return {
            **base,
            "date": ts(s),
            "message": message,
            "flag": flag,
            "scope": scope,
            "sector": sector,
            "lap_number": lap,
            "category": "Other",
        }

    year = (("year", 2024),)
    race = (("session_key", RACE),)
    return {
        ("meetings", year): [
            {"meeting_key": 1, "year": 2024, "date_start": ts(-3000), "circuit_key": 63}
        ],
        ("sessions", year): [
            {
                "session_key": RACE,
                "meeting_key": 1,
                "session_name": "Race",
                "year": 2024,
                "date_start": ts(0),
                "date_end": ts(1800),
                "is_cancelled": False,
            }
        ],
        ("laps", race): laps,
        ("stints", race): [
            # Driver 1: OpenF1 starts stint 2 on the in-lap (6); lap 7 is the pit-out lap.
            stint(1, 1, 1, 5, "MEDIUM", 0),
            stint(1, 2, 6, 21, "HARD", 0),
            # Driver 2: a zero-length stint between two real ones.
            stint(2, 1, 1, 8, "SOFT", 3),
            stint(2, 2, 9, 8, "MEDIUM", 0),
            stint(2, 3, 9, 20, "MEDIUM", 0),
            stint(3, 1, 1, 18, "HARD", 0),
            stint(3, 2, 19, 20, "INTERMEDIATE", 0),
        ],
        ("pit", race): [
            {**base, "date": ts(530), "driver_number": 1, "lap_number": 6, "lane_duration": 22.0},
            {**base, "date": ts(712), "driver_number": 2, "lap_number": 8, "lane_duration": 22.0},
        ],
        ("race_control", race): [
            rc(0, "SESSION STARTED", lap=1),
            rc(912, "VIRTUAL SAFETY CAR DEPLOYED", lap=11),
            rc(996, "VIRTUAL SAFETY CAR ENDING", lap=12),
            rc(1011, "TRACK CLEAR", "CLEAR", "Track", lap=12),
            rc(1260, "CAR 3 (CCC) TIME 1:30.000 DELETED - TRACK LIMITS AT TURN 4 LAP 13 15:21:00"),
            rc(1272, "DOUBLE YELLOW IN TRACK SECTOR 3", "DOUBLE YELLOW", "Sector", 3, 15),
            rc(1284, "CLEAR IN TRACK SECTOR 3", "CLEAR", "Sector", 3, 15),
            rc(1360, "YELLOW IN TRACK SECTOR 5", "YELLOW", "Sector", 5, 16),
            rc(1370, "CLEAR IN TRACK SECTOR 5", "CLEAR", "Sector", 5, 16),
            rc(1380, "CAR 3 (CCC) LAP 13 WILL BE REINSTATED"),
            rc(1400, "CAR 1 (AAA) TIME 1:31.234 DELETED - TRACK LIMITS AT TURN 1"),
            rc(1452, "SAFETY CAR IN THIS LAP", lap=17),
            rc(1536, "TRACK CLEAR", "CLEAR", "Track", lap=18),
            rc(1801.234, "CHEQUERED FLAG", "CHEQUERED", "Track", lap=20),
            rc(1900, "SESSION FINISHED", lap=20),
        ],
        ("weather", race): [
            {**base, "date": ts(s), "track_temperature": 30.0 + s / 60, "rainfall": 0}
            for s in range(-300, 2000, 60)
        ],
        ("intervals", race): [
            {
                **base,
                "date": ts(s),
                "driver_number": d,
                "interval": None if d == 1 else ("+1 LAP" if d == 3 and s > 1500 else 1.5 * d),
                "gap_to_leader": None if d == 1 else 2.0 * d,
            }
            for s in range(0, 2000, 30)
            for d in (1, 2, 3)
        ],
        ("position", race): [
            {**base, "date": ts(s), "driver_number": d, "position": d}
            for s in range(0, 2000, 60)
            for d in (1, 2, 3)
        ],
        ("session_result", race): [
            {**base, "driver_number": d, "position": d, "number_of_laps": 20} for d in (1, 2, 3)
        ],
        ("drivers", race): [{**base, "driver_number": d} for d in (1, 2, 3)],
    }


@pytest.fixture
def references(tmp_path):
    csv = tmp_path / "events.csv"
    csv.write_text(
        "season,meeting_key,meeting_name,event_rules,race_laps,hard,medium,soft,source\n"
        "2024,1,Test Grand Prix,,20,C1,C2,C3,https://example.test/nomination\n"
    )
    return load_references(csv)


def _build(tmp_path, api, references, name="full"):
    raw, db = tmp_path / name / "raw", tmp_path / name / "db"
    ingest(make_client(raw / "dev", FakeFetch(api)), [2024], DATA_CFG)
    build_mod.build("dev", raw, db, allowed_seasons=DEV, references=references, clean=CLEAN)
    return db


@pytest.fixture
def race(tmp_path, references):
    db = _build(tmp_path, rich_api(), references)
    acc = Access("dev", db, dev_seasons=DEV)
    yield acc, db
    acc.close()


def laps(acc, t=None, cols="driver_number, lap_number, exclusion_reason"):
    t = at(10_000) if t is None else t
    return acc.as_of("laps_clean", t).project(cols).order("driver_number, lap_number").fetchall()


def reasons(acc, driver, t=None):
    return {n: r for d, n, r in laps(acc, t) if d == driver}


# --- track status --------------------------------------------------------------------------


def _states(events):
    intervals, restarts = status_intervals([(at(s), e) for s, e in events])
    return [(st, None if a is None else (a - T0).total_seconds()) for st, a, _ in intervals], [
        (r - T0).total_seconds() for r in restarts
    ]


def test_vsc_lasts_until_track_clear_not_vsc_ending():
    states, _ = _states([(0, "START"), (10, "VSC"), (20, "VSC_END"), (35, "CLEAR")])
    assert states == [("UNKNOWN", None), ("GREEN", 0), ("VSC", 10), ("GREEN", 35)]


def test_vsc_upgraded_to_safety_car():
    states, _ = _states([(0, "START"), (10, "VSC"), (20, "SC"), (30, "SC_END"), (40, "CLEAR")])
    assert states == [("UNKNOWN", None), ("GREEN", 0), ("VSC", 10), ("SC", 20), ("GREEN", 40)]


def test_conflicting_message_is_unknown_until_resolved():
    states, _ = _states([(0, "START"), (10, "SC_END"), (20, "VSC_END"), (30, "CLEAR")])
    assert states == [("UNKNOWN", None), ("GREEN", 0), ("UNKNOWN", 10), ("GREEN", 30)]


def test_unknown_before_session_start_and_without_messages():
    states, _ = _states([(-50, "CLEAR"), (-40, "SC"), (0, "START")])
    assert states == [("UNKNOWN", None), ("GREEN", 0)]
    assert _states([]) == ([("UNKNOWN", None)], [])


def test_red_flag_restart_and_rolling_start():
    events = [(0, "START"), (10, "RED"), (20, "CLEAR"), (25, "START"), (30, "RED")]
    events += [(40, "ROLLING"), (50, "START"), (60, "SC_END"), (70, "CLEAR"), (80, "FINISH")]
    states, restarts = _states(events)
    assert states == [
        ("UNKNOWN", None),
        ("GREEN", 0),
        ("RED", 10),
        ("GREEN", 25),
        ("RED", 30),
        ("SC", 50),
        ("GREEN", 70),
        ("FINISHED", 80),
    ]
    assert restarts == [25, 50]


def test_qualifying_segments_restart_after_finish():
    states, restarts = _states([(0, "START"), (10, "FINISH"), (20, "START"), (30, "FINISH")])
    assert [s for s, _ in states] == ["UNKNOWN", "GREEN", "FINISHED", "GREEN", "FINISHED"]
    assert restarts == []


def test_track_status_end_is_masked_until_reached(race):
    acc, _ = race

    def vsc(t):
        rel = acc.as_of("track_status", t).filter("kind = 'VSC'").project("start_at, end_at")
        return rel.fetchall()

    assert vsc(at(1000)) == [(at(912), None)]  # after "VSC ending", before TRACK CLEAR
    assert vsc(at(1011)) == [(at(912), None)]  # end known strictly after it happens
    assert vsc(at(1011) + EPS) == [(at(912), at(1011))]


# --- stints, tyre age, pit stops -----------------------------------------------------------


def test_stint_boundaries_are_reconstructed(race):
    acc, _ = race
    rows = (
        acc.as_of("stints_clean", at(10_000))
        .project("driver_number, stint_number, lap_start, lap_end, compound, boundary_source")
        .order("driver_number, stint_number")
        .fetchall()
    )
    assert rows == [
        (1, 1, 1, 6, "MEDIUM", "first"),
        (1, 2, 7, 20, "HARD", "shifted"),  # in-lap 6 moved back; lap 21 is after the flag
        (2, 1, 1, 8, "SOFT", "first"),
        (2, 2, 9, 20, "MEDIUM", "pit_out"),  # zero-length OpenF1 stint dropped
        (3, 1, 1, 18, "HARD", "first"),
        (3, 2, 19, 20, "INTERMEDIATE", "pit_out"),
    ]


def test_tyre_age_counts_every_lap_on_the_set(race):
    acc, _ = race
    rows = laps(acc, cols="driver_number, lap_number, compound, compound_code, tyre_age, stint_lap")
    by = {(d, n): r for d, n, *r in rows}
    assert by[(1, 6)] == ["MEDIUM", "C2", 6, 6]
    assert by[(1, 7)] == ["HARD", "C1", 1, 1]  # out-lap = age 1 on a new set
    assert by[(2, 1)] == ["SOFT", "C3", 4, 1]  # used set: tyre_age_at_start 3
    assert by[(3, 19)] == ["INTERMEDIATE", None, 1, 1]


def test_pit_stops_union_sources(race):
    acc, _ = race
    rows = (
        acc.as_of("pit_stops", at(10_000))
        .project("driver_number, in_lap, tyre_change, compound_before, compound_after, sources")
        .order("driver_number, in_lap")
        .fetchall()
    )
    assert rows == [
        (1, 6, True, "MEDIUM", "HARD", ["pit_out", "pit_record", "stint"]),
        (2, 8, True, "SOFT", "MEDIUM", ["pit_out", "pit_record", "stint"]),
        (3, 18, True, "HARD", "INTERMEDIATE", ["pit_out", "stint"]),
    ]


# --- lap classification --------------------------------------------------------------------


def test_primary_exclusion_reasons(race):
    acc, _ = race
    d1 = reasons(acc, 1)
    assert d1 == {
        1: "first_lap",
        2: None,
        3: None,
        4: None,
        5: None,
        6: "pit_lap",
        7: "pit_lap",
        8: None,
        9: None,
        10: None,
        11: "neutralised",  # overlaps the VSC
        12: "neutralised",  # starts after "VSC ending", before TRACK CLEAR
        13: None,
        14: "deleted",
        15: "double_yellow",
        16: None,  # single yellow: recorded, not excluded
        17: "status_unknown",
        18: "status_unknown",
        19: "wet_conditions",  # ends after another driver's intermediate stint started
        20: "wet_conditions",
        21: "post_finish",
    }
    d3 = reasons(acc, 3)
    assert d3[4] == "outlier"
    assert d3[13] is None  # deleted, then reinstated
    assert d3[14] == "double_yellow" and d3[15] is None  # lap 15 starts when the flag clears
    assert d3[18] == "pit_lap" and d3[19] == "wet_conditions"
    flags = laps(acc, cols="driver_number, lap_number, single_yellow, neutralised")
    assert (1, 16, True, False) in flags and (1, 12, False, True) in flags


def test_deletions_apply_from_their_own_timestamps(race):
    acc, _ = race
    assert reasons(acc, 3, at(1260))[13] is None  # message not yet issued
    assert reasons(acc, 3, at(1260) + EPS)[13] == "deleted"
    assert reasons(acc, 3, at(1380))[13] == "deleted"
    assert reasons(acc, 3, at(1380) + EPS)[13] is None  # reinstated
    assert reasons(acc, 1, at(1400) + EPS)[14] == "deleted"  # resolved by lap time
    assert reasons(acc, 1, at(1399))[14] is None


def test_later_wet_tyres_do_not_change_earlier_laps(race):
    acc, _ = race
    assert reasons(acc, 1, at(1630))[18] == "status_unknown"
    assert reasons(acc, 1)[18] == "status_unknown"  # unchanged after the switch to inters


def test_context_is_observed_strictly_before_lap_start(race):
    acc, _ = race
    rows = laps(
        acc,
        cols="driver_number, lap_number, track_temperature, weather_age_s, interval_ahead_s, "
        "interval_kind, position",
    )
    by = {(d, n): r for d, n, *r in rows}
    # Driver-1 lap 3 starts at 180 s, exactly at a weather sample: the earlier one is used.
    assert by[(1, 3)][:2] == [32.0, 60.0]
    assert by[(1, 3)][2:4] == [None, "missing"]  # leader has no car ahead
    assert by[(2, 3)][2:5] == [3.0, "seconds", 2]
    assert by[(3, 19)][3] == "lapped"


def test_missing_weather_never_excludes_a_lap(tmp_path, references):
    api = rich_api()
    del api[("weather", (("session_key", RACE),))]
    acc = Access("dev", _build(tmp_path, api, references, "nowx"), dev_seasons=DEV)
    rows = laps(acc, cols="driver_number, lap_number, exclusion_reason, weather_age_s")
    assert all(r[3] is None for r in rows)
    assert {(d, n): r for d, n, r, _ in rows}[(1, 2)] is None
    acc.close()


def test_red_flag_and_restart_lap(tmp_path, references):
    api = rich_api()
    msgs = api[("race_control", (("session_key", RACE),))]
    base = {"session_key": RACE, "meeting_key": 1, "category": "Flag", "scope": None}
    msgs += [
        {
            **base,
            "date": ts(600),
            "flag": "RED",
            "scope": "Track",
            "message": "RED FLAG",
            "lap_number": 7,
        },
        {**base, "date": ts(600.5), "flag": None, "message": "SESSION ABORTED", "lap_number": 7},
        {**base, "date": ts(700), "flag": "CLEAR", "scope": "Track", "message": "TRACK CLEAR"},
        {**base, "date": ts(720), "flag": None, "message": "SESSION STARTED", "lap_number": 9},
    ]
    acc = Access("dev", _build(tmp_path, api, references, "red"), dev_seasons=DEV)
    d1 = reasons(acc, 1)
    assert (d1[7], d1[8], d1[9], d1[10]) == ("red_flag", "red_flag", "first_lap", None)
    elig = acc.as_of("race_eligibility", at(10_000)).project("red_flag_after_lap1").fetchall()
    assert elig == [(True,)]
    acc.close()


LAP1_RESTART = 170  # standing restart after a red flag during lap 1


def lap1_red_flag_api() -> dict:
    """Red flag during lap 1 (45 s), lap 2 is the red-flag lap, standing restart at 170 s.
    As at 2024 Suzuka and Monaco, OpenF1 restamps every lap 1 with the restart time."""
    api = rich_api()
    race = (("session_key", RACE),)
    for lap in api[("laps", race)]:
        if lap["lap_number"] == 1:
            lap["date_start"] = ts(LAP1_RESTART)
    base = {"session_key": RACE, "meeting_key": 1, "category": "Flag", "sector": None}
    api[("race_control", race)] += [
        {**base, "date": ts(45), "flag": "RED", "scope": "Track", "message": "RED FLAG",
         "lap_number": 1},
        {**base, "date": ts(45.5), "flag": None, "scope": None, "message": "SESSION ABORTED",
         "lap_number": 1},
        {**base, "date": ts(LAP1_RESTART), "flag": None, "scope": None,
         "message": "SESSION STARTED", "lap_number": 2},
    ]  # fmt: skip
    return api


def test_restart_after_lap1_red_flag_with_restamped_lap1(tmp_path, references):
    acc = Access("dev", _build(tmp_path, lap1_red_flag_api(), references, "red1"), dev_seasons=DEV)
    for d in (1, 2, 3):
        r = reasons(acc, d)
        assert (r[1], r[2], r[3]) == ("first_lap", "red_flag", "first_lap"), d
    assert reasons(acc, 1)[4] is None
    acc.close()


def test_prefix_invariance_after_lap1_red_flag(tmp_path, references):
    db = _build(tmp_path, lap1_red_flag_api(), references, "red1")
    for s in (40, 45, 46, 90, 95, 169, LAP1_RESTART, LAP1_RESTART + 1e-6, 181, 260, 270, 365):
        t = at(s)
        trunc = truncated_build(
            db / "dev.duckdb", tmp_path / f"trunc_{s}", t, [RACE],
            allowed_seasons=DEV, references=references, clean=CLEAN,
        )  # fmt: skip
        assert views(db, t, [RACE], DEV) == views(trunc.parent, t, [RACE], DEV), s


# --- pit passages without a tyre change ----------------------------------------------------

# Driver 2 drives through the pit lane behind the safety car (in-lap 12, under the VSC) and
# driver 3 serves a drive-through (in-lap 15). OpenF1 opens a stint at each passage, on the
# same compound with the tyre age continuing exactly: the same set.
PASSAGES = {(2, 13), (3, 16)}


def passage_api(driver3_age: int = 15) -> dict:
    api = rich_api()
    race = (("session_key", RACE),)
    base = {"session_key": RACE, "meeting_key": 1}
    for lap in api[("laps", race)]:
        if (lap["driver_number"], lap["lap_number"]) in PASSAGES:
            lap["is_pit_out_lap"] = True
    stints = [s for s in api[("stints", race)] if s["driver_number"] == 1]

    def stint(d, k, start, end, compound, age):
        return {**base, "driver_number": d, "stint_number": k, "lap_start": start,
                "lap_end": end, "compound": compound, "tyre_age_at_start": age}  # fmt: skip

    api[("stints", race)] = stints + [
        stint(2, 1, 1, 8, "SOFT", 3),
        stint(2, 2, 9, 12, "MEDIUM", 0),
        stint(2, 3, 13, 20, "MEDIUM", 4),  # 0 + (13 - 9)
        stint(3, 1, 1, 15, "HARD", 0),
        stint(3, 2, 16, 18, "HARD", driver3_age),  # 0 + (16 - 1) continues the set
        stint(3, 3, 19, 20, "INTERMEDIATE", 0),
    ]
    api[("pit", race)] += [
        {**base, "date": ts(1075), "driver_number": 2, "lap_number": 12, "lane_duration": 25.0},
        {**base, "date": ts(1365), "driver_number": 3, "lap_number": 15, "lane_duration": 21.0},
    ]
    rc = {**base, "category": "Other", "flag": None, "scope": None, "sector": None}
    api[("race_control", race)] += [
        {**rc, "date": ts(1000), "message": "SAFETY CAR THROUGH THE PIT LANE", "lap_number": 12},
        {**rc, "date": ts(1200), "lap_number": 14,
         "message": "FIA STEWARDS: DRIVE THROUGH PENALTY FOR CAR 3 (CCC) - SPEEDING IN THE PIT "
                    "LANE"},
    ]  # fmt: skip
    return api


def test_pit_passage_on_the_same_set_is_not_a_stint(tmp_path, references):
    db = _build(tmp_path, passage_api(), references, "passage")
    acc = Access("dev", db, dev_seasons=DEV)
    try:
        stints = (
            acc.as_of("stints_clean", at(10_000))
            .filter("driver_number IN (2, 3)")
            .project("driver_number, stint_number, lap_start, lap_end, compound, tyre_age_at_start")
            .order("driver_number, stint_number")
            .fetchall()
        )
        assert stints == [
            (2, 1, 1, 8, "SOFT", 3),
            (2, 2, 9, 20, "MEDIUM", 0),  # passage at in-lap 12 inside the set
            (3, 1, 1, 18, "HARD", 0),  # drive-through at in-lap 15 inside the set
            (3, 2, 19, 20, "INTERMEDIATE", 0),
        ]
        stops = (
            acc.as_of("pit_stops", at(10_000))
            .filter("driver_number IN (2, 3)")
            .project("driver_number, in_lap, tyre_change, compound_after, sources")
            .order("driver_number, in_lap")
            .fetchall()
        )
        assert stops == [
            (2, 8, True, "MEDIUM", ["pit_out", "pit_record", "stint"]),
            (2, 12, False, None, ["continuation", "pit_out", "pit_record"]),
            (3, 15, False, None, ["continuation", "pit_out", "pit_record"]),
            (3, 18, True, "INTERMEDIATE", ["pit_out", "stint"]),
        ]
        cols = "driver_number, lap_number, exclusion_reason, stint_number, tyre_age, stint_lap"
        by = {(d, n): r for d, n, *r in laps(acc, cols=cols)}
        assert by[(2, 12)][0] == by[(2, 13)][0] == "pit_lap"  # passage laps stay pit laps
        assert by[(3, 15)][0] == by[(3, 16)][0] == "pit_lap"
        assert by[(2, 14)][1:] == [2, 6, 6]  # tyre age and stint lap run on through the passage
        assert by[(3, 17)][1:] == [1, 17, 17]
        frame = scoring.origin_frame(acc)
        origins = set(zip(frame["driver_number"].tolist(), frame["stint_number"].tolist(),
                          strict=True))  # fmt: skip
        assert origins == {(1, 2), (2, 2)}  # no origin at a passage (3's inters: wet)
    finally:
        acc.close()


def test_near_miss_tyre_age_keeps_the_boundary(tmp_path, references):
    """Age off by one: not shown to be the same set, so OpenF1's boundary stays."""
    db = _build(tmp_path, passage_api(driver3_age=14), references, "near")
    acc = Access("dev", db, dev_seasons=DEV)
    try:
        rows = (
            acc.as_of("pit_stops", at(10_000))
            .filter("driver_number = 3")
            .project("in_lap, tyre_change")
            .order("in_lap")
            .fetchall()
        )
        assert rows == [(15, True), (18, True)]
    finally:
        acc.close()


def test_prefix_invariance_across_pit_passages(tmp_path, references):
    db = _build(tmp_path, passage_api(), references, "passage")
    for s in (990, 1075, 1081.9, 1082, 1082.000001, 1172, 1173, 1365, 1373, 1374,
              1374.000001, 1464, 1465, 1560):  # fmt: skip
        t = at(s)
        trunc = truncated_build(
            db / "dev.duckdb", tmp_path / f"trunc_{s}", t, [RACE],
            allowed_seasons=DEV, references=references, clean=CLEAN,
        )  # fmt: skip
        assert views(db, t, [RACE], DEV) == views(trunc.parent, t, [RACE], DEV), s


def test_green_flag_share_counts_unknown_as_not_green(race):
    acc, _ = race
    rel = acc.as_of("race_eligibility", at(10_000)).project(
        "race_laps_completed, green_flag_share, dry, red_flag_after_lap1, eligible"
    )
    # Leader laps 11-12 (VSC) and 17-18 (unknown) are not green: 16 of 20.
    assert rel.fetchall() == [(20, 0.8, False, False, False)]


def test_race_eligibility_is_retrospective(race):
    acc, _ = race
    # Fixed at the chequered flag (1801.234 s), when the leader's last counted lap is decided.
    assert acc.as_of("race_eligibility", at(1801.234)).fetchall() == []
    assert len(acc.as_of("race_eligibility", at(1801.234) + EPS).fetchall()) == 1


# --- availability at the forecast timestamp ------------------------------------------------


def test_information_at_exact_out_lap_start(race):
    """At t0 = out-lap start (T1 origin) only records with available_at < t0 are visible."""
    acc, _ = race
    t0 = at(722)  # driver-2 out-lap (lap 9) starts

    def stints(t):
        return (
            acc.as_of("stints_clean", t)
            .filter("driver_number = 2")
            .project("stint_number, lap_end")
            .order("stint_number")
            .fetchall()
        )

    assert stints(t0) == [(1, None)]  # the new stint and the old stint's end are not known yet
    assert stints(t0 + EPS) == [(1, 8), (2, None)]
    visible = {n for d, n, _ in laps(acc, t0) if d == 2}
    assert max(visible) == 7  # the in-lap (8) is classified once lap 9 has started
    assert 8 in {n for d, n, _ in laps(acc, t0 + EPS) if d == 2}


def test_shifted_boundary_is_decided_one_lap_later(race):
    acc, _ = race
    # OpenF1 says stint 2 starts on lap 6; only lap 7's pit-out flag (start 540) settles it.
    assert [r for r in laps(acc, at(540)) if r[0] == 1][-1][1] == 4
    assert {n for d, n, _ in laps(acc, at(540) + EPS) if d == 1} >= {5, 6}


# --- prefix invariance ---------------------------------------------------------------------

CUTOFFS = [300, 545, 722, 722.000001, 912, 1000, 1011, 1015, 1270, 1280, 1300, 1385, 1410, 1500]
CUTOFFS += [1540, 1650, 1801.234, 1802, 1905]


def test_prefix_invariance_on_synthetic_race(race, references, tmp_path):
    _, db = race
    for s in CUTOFFS:
        t = at(s)
        trunc = truncated_build(
            db / "dev.duckdb",
            tmp_path / f"trunc_{s}",
            t,
            [RACE],
            allowed_seasons=DEV,
            references=references,
            clean=CLEAN,
        )
        assert views(db, t, [RACE], DEV) == views(trunc.parent, t, [RACE], DEV), s


def test_future_rewrite_of_wet_tyres_and_reinstatement(tmp_path, references):
    """Rewriting records after t (no switch to inters, no reinstatement) keeps earlier views."""
    t = at(1370)
    rewritten = copy.deepcopy(rich_api())
    race = (("session_key", RACE),)
    for s in rewritten[("stints", race)]:
        if s["compound"] == "INTERMEDIATE":
            s["compound"] = "HARD"
    rewritten[("race_control", race)] = [
        m for m in rewritten[("race_control", race)] if "REINSTATED" not in m["message"]
    ]
    a = _build(tmp_path, rich_api(), references, "a")
    b = _build(tmp_path, rewritten, references, "b")
    assert views(a, t, [RACE], DEV) == views(b, t, [RACE], DEV)


def test_rebuild_is_deterministic(race, references, tmp_path):
    _, db = race
    again = build_mod.build(
        "dev",
        db.parent / "raw",
        tmp_path / "again",
        allowed_seasons=DEV,
        references=references,
        clean=CLEAN,
    )
    assert build_mod.table_digests(db / "dev.duckdb") == build_mod.table_digests(again)


# --- references ----------------------------------------------------------------------------


def test_committed_references_cover_dev_races():
    refs = load_references()
    n = {s: sum(r["season"] == s for r in refs) for s in (2023, 2024, 2025)}
    assert n == {2023: 22, 2024: 24, 2025: 24} and len(refs) == 70
    rules = {(r["season"], r["meeting_key"]): r for r in refs}
    assert rules[(2023, 1221)]["max_set_age_laps"] == 18
    assert rules[(2025, 1261)]["min_pit_stops"] == 2  # Monaco
    assert rules[(2025, 1275)]["max_set_age_laps"] == 25  # Qatar


@pytest.mark.parametrize(
    "row",
    [
        "2024,1,X,,20,C3,C2,C1,https://e.test",  # softest first
        "2024,1,X,,20,C1,C2,C3,",  # no source
        "2024,1,X,,20,C1,C2,S,https://e.test",  # not an absolute designation
    ],
)
def test_reference_validation(tmp_path, row):
    csv = tmp_path / "events.csv"
    csv.write_text(
        "season,meeting_key,meeting_name,event_rules,race_laps,hard,medium,soft,source\n"
        + row
        + "\n"
    )
    with pytest.raises(ValueError):
        load_references(csv)


def test_wet_switch_counts_from_the_out_lap_not_openf1_in_lap(tmp_path, references):
    """OpenF1 starting the intermediate stint on the in-lap must not flag earlier laps wet."""
    api = rich_api()
    stints = api[("stints", (("session_key", RACE),))]
    for s in stints:
        if s["driver_number"] == 3:
            s.update({1: {"lap_end": 17}, 2: {"lap_start": 18}}[s["stint_number"]])
    acc = Access("dev", _build(tmp_path, api, references, "wetshift"), dev_seasons=DEV)
    # Driver-1 lap 18 ends (1621 s) after driver 3's in-lap starts (1554 s), before the
    # intermediate out-lap starts (1644 s).
    assert reasons(acc, 1)[18] == "status_unknown"
    assert reasons(acc, 1)[19] == "wet_conditions"
    acc.close()
