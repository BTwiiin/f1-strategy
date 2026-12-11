"""The single-race report (M9) reproduces the committed 2024 results for race 9617: B2's
forecasts equal M5's, the pit-loss row equals S10's and the strategy row equals
``reports/strategy_2024.csv``."""

import csv

import numpy as np
import pytest
from test_dev_data import _has_m3

from f1_strategy import race_report, runtime
from f1_strategy.season_strategy import COLUMNS

needs_db = pytest.mark.skipif(not _has_m3(), reason="development database with M3 tables not built")
RACE = 9617
KEY = ("session_key", "driver_number", "stint_number", "stint_lap")


@needs_db
def test_b2_forecasts_equal_m5():
    grid, b2 = race_report.forecasts(2024, RACE)
    sel = np.flatnonzero(grid["eligible"].astype(bool))
    got = {tuple(int(grid[c][i]) for c in KEY): repr(float(b2[i])) for i in sel}
    with (runtime.REPORTS / "m5_baselines" / "forecasts_2024.csv").open() as f:
        m5 = {tuple(int(r[c]) for c in KEY): r["B2"] for r in csv.DictReader(f)
              if int(r["session_key"]) == RACE}  # fmt: skip
    assert got and got == m5


@needs_db
def test_pit_loss_row_equals_s10():
    p = race_report.pit_loss(2024, RACE)
    line = (f"| {RACE} | {p['path']} | {p['earlier_stops_used']} | {p['estimate']:.2f} | "
            f"{p['own_stops']} | {p['own_median']:.2f} | {p['error']:+.2f} | {p['naive']:.2f} | "
            f"{p['naive_error']:+.2f} |")  # fmt: skip
    assert line in (runtime.REPORTS / "m5_baselines.md").read_text()


@needs_db
@pytest.mark.slow
def test_strategy_row_equals_strategy_2024():
    row = race_report.strategy(2024, RACE)
    with (runtime.REPORTS / "strategy_2024.csv").open() as f:
        ref = next(r for r in csv.DictReader(f) if int(r["race"]) == RACE)
    assert {c: str(row[c]) for c in COLUMNS} == ref
