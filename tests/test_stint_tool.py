"""Stint forecast tool: observed origins reproduce M5's B2 forecasts bit for bit; a hypothetical
origin with the same inputs gives the same numbers; refusals; L2 (the forecast of a
hypothetical origin is unchanged when records known from its checkpoint on are rewritten)."""

import csv

import numpy as np
import pytest
from scramble import scrambled_copy
from test_dev_data import DB, _has_m3

from f1_strategy import runtime, stint_tool
from f1_strategy.data import access

pytestmark = pytest.mark.skipif(
    not _has_m3(), reason="development database with M3 tables not built"
)
M5_FILE = runtime.REPORTS / "m5_baselines" / "forecasts_2024.csv"
# Fixed rule: in each race, the two lowest (driver, stint) origins of M5 whose 15 stint laps
# lie within the race.
RACES = {9472: 57, 9480: 50, 9617: 56}  # scheduled laps
HYPOTHETICAL = (9617, 1, 30, "MEDIUM")  # driver 1 really pitted onto C2 at lap 26


def _m5_origins() -> list[tuple[tuple, dict[int, str]]]:
    by: dict[tuple, dict[int, str]] = {}
    with M5_FILE.open() as f:
        for r in csv.DictReader(f):
            sk = int(r["session_key"])
            if sk in RACES and int(r["lap_start"]) + 14 <= RACES[sk]:
                key = (sk, int(r["driver_number"]), int(r["stint_number"]), int(r["lap_start"]),
                       r["compound_code"], int(r["tyre_age_at_start"]))  # fmt: skip
                by.setdefault(key, {})[int(r["stint_lap"])] = r["B2"]
    picked = []
    for sk in RACES:
        picked += sorted((k, v) for k, v in by.items() if k[0] == sk)[:2]
    return picked


@pytest.mark.parametrize("origin", _m5_origins() if M5_FILE.exists() else [],
                         ids=lambda o: "-".join(map(str, o[0][:3])))  # fmt: skip
def test_observed_origins_equal_m5_b2(origin):
    """Internal forecasts (``forecast_at``) equal M5's on all 15 stint laps; the JSON carries
    the same numbers except at the out-lap, which it leaves out."""
    (sk, d, _, lap, code, age), m5 = origin
    out = stint_tool.forecast(sk, d, lap, code, age, 15)
    assert out["status"] == "ok" and out["origin"]["kind"] == "observed"
    r = stint_tool.resolve(sk, d, lap, code, age, 15)
    f = stint_tool.forecast_at(2024, sk, d, r["fitted"], r["t0"], r["laps"])
    internal = {int(j): repr(float(v)) for j, v in zip(f["grid"]["stint_lap"], f["values"],
                                                       strict=True)}  # fmt: skip
    assert internal == m5
    assert {x["stint_lap"]: repr(x["forecast"]) for x in out["laps"][1:]} == {
        j: v for j, v in m5.items() if j > 1}  # fmt: skip
    assert out["laps"][0]["forecast"] is None


def test_six_origins_in_three_races_are_checked():
    assert len(_m5_origins()) == 6 and len({o[0][0] for o in _m5_origins()}) == 3


def test_hypothetical_path_equals_observed_path():
    sk, d, lap = 9617, 1, 26
    r = stint_tool.resolve(sk, d, lap, "HARD", 0, None)
    assert r["kind"] == "observed"
    observed = stint_tool.forecast_at(2024, sk, d, r["fitted"], r["t0"], r["laps"])
    fitted = {"stint_number": 0, "lap_start": lap, "compound": "HARD", "compound_code": "C2",
              "tyre_age_at_start": 0}  # fmt: skip
    f = stint_tool.forecast_at(2024, sk, d, fitted, r["t0"], r["laps"])
    assert [repr(float(x)) for x in f["values"]] == [repr(float(x)) for x in observed["values"]]


def test_hypothetical_output():
    out = stint_tool.forecast(*HYPOTHETICAL, laps=20)
    assert out["status"] == "ok" and out["origin"]["kind"] == "hypothetical"
    laps = out["laps"]
    assert [r["stint_lap"] for r in laps] == list(range(1, 21))
    assert laps[0]["band_low"] is None  # stint lap 1: the out-lap is never scored
    assert laps[0]["forecast"] is None and laps[0]["note"] == stint_tool.OUT_LAP_NOTE
    assert all("note" not in r for r in laps[1:])
    assert all(r["band_low"] < r["forecast"] < r["band_high"] for r in laps[1:15])
    assert all(r["band_low"] is None for r in laps[15:])  # beyond stint lap 15
    assert stint_tool.CAVEATS["horizon"] in out["caveats"]
    assert stint_tool.CAVEATS["hypothetical_band"] in out["caveats"]
    assert stint_tool.CAVEATS["dry"] in out["caveats"]


@pytest.mark.parametrize("args, reason", [
    ((9531, 1, 26, "HARD"), "wet_race"),
    ((9617, 1, 26, "C5"), "not_dry_compound"),
    ((9472, 1, 18, "INTERMEDIATE"), "not_dry_compound"),
    ((9617, 1, 20, "SOFT", 70, 15), "beyond_history_age"),
    ((9617, 1, 3, "HARD"), "no_driver_level"),
    ((9617, 999, 26, "HARD"), "unknown_driver"),
    ((1, 1, 26, "HARD"), "not_a_development_race"),
    ((9617, 1, 50, "HARD", 0, 10), "beyond_race"),
    ((9617, 1, 60, "HARD"), "beyond_race"),
])  # fmt: skip
def test_refusals(args, reason):
    out = stint_tool.forecast(*args)
    assert out["status"] == "refused" and out["reason"] == reason and out["message"]


def test_holdout_race_is_refused_without_opening_the_holdout_database(monkeypatch):
    def sealed(*_):
        raise AssertionError("the holdout database must not be requested")

    monkeypatch.setattr(access, "verify_frozen", sealed)
    out = stint_tool.forecast(9850, 1, 26, "HARD")  # a 2025 race key
    assert out["reason"] == "not_a_development_race"


def test_l2_hypothetical_forecast_ignores_records_known_after_its_checkpoint(monkeypatch,
                                                                            tmp_path):  # fmt: skip
    """Records known from the checkpoint on are rewritten in a copy of the database: the
    forecast and its basis stay identical; a later checkpoint's forecast changes or is refused,
    so the scramble is effective."""
    r = stint_tool.resolve(*HYPOTHETICAL, 0, None)
    later = stint_tool.resolve(9617, 1, 40, "MEDIUM", 0, 10)
    before = stint_tool.forecast_at(2024, 9617, 1, r["fitted"], r["t0"], r["laps"])
    after = stint_tool.forecast_at(2024, 9617, 1, later["fitted"], later["t0"], later["laps"])
    monkeypatch.setattr(runtime, "DB_DIR", scrambled_copy(DB, tmp_path / "s", r["t0"]).parent)
    got = stint_tool.forecast_at(2024, 9617, 1, r["fitted"], r["t0"], r["laps"])
    assert np.array_equal(got["values"], before["values"]) and got["basis"] == before["basis"]
    try:  # a refusal (the rewritten laps are no longer clean) also shows the change
        moved = stint_tool.forecast_at(2024, 9617, 1, later["fitted"], later["t0"], later["laps"])[
            "values"
        ]
    except stint_tool.Refusal:
        moved = None
    assert moved is None or not np.array_equal(moved, after["values"])
