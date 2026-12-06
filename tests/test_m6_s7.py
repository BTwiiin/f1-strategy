"""M6-S7: 2023 B2 forecasts as conformal sources (D37, D38). The source rule and the error
table on synthetic arrays; on the development database L1 on 2023 cuts, L7 on every 2023
window and L2 for the 2023 path. The database tests read forecasts and histories only: no
target, error or accuracy figure (D38)."""

from datetime import timedelta

import numpy as np
import pytest
from prefix import truncated_build
from scramble import scrambled_copy
from test_dev_data import DB, DB_DIR, DEV, _has_m3

from f1_strategy import baseline_run, m6_run
from f1_strategy.data.access import Access
from f1_strategy.forecast import harness, origins, scoring, support
from f1_strategy.forecast.b2 import B2
from f1_strategy.forecast.information import AsOf

EPS = timedelta(microseconds=1)
needs_db = pytest.mark.skipif(not _has_m3(), reason="development database with M3 tables not built")


# --- source rule and error table (synthetic) --------------------------------------------------


def test_source_needs_dry_fit_and_min_history():
    burn_in = {
        1: {"history_races": 10, "b2_fit": True},
        2: {"history_races": 9, "b2_fit": True},
        3: {"history_races": 12, "b2_fit": False},
        4: {"history_races": 11, "b2_fit": True},
    }
    got = m6_run.s7_sources(burn_in, {1: True, 2: True, 3: True, 4: False}, 10)
    assert {sk: r["source"] for sk, r in got.items()} == {1: True, 2: False, 3: False, 4: False}
    assert got[1] == {"history_races": 10, "b2_fit": True, "dry": True, "source": True}


def _grid(origins_, laps=3):
    rows = [(sk, d, k, j, e) for sk, d, k, e in origins_ for j in range(1, laps + 1)]
    cols = ("session_key", "driver_number", "stint_number", "stint_lap", "eligible")
    g = {c: np.array([r[i] for r in rows]) for i, c in enumerate(cols)}
    g["season"] = np.full(len(rows), 2023)
    return g


def test_errors_only_for_source_origins_and_counts():
    # race 1 source, race 2 dry not source, race 3 non-dry, race 4 dry without a fit.
    sources = {
        1: {"dry": True, "b2_fit": True, "source": True},
        2: {"dry": True, "b2_fit": True, "source": False},
        3: {"dry": False, "b2_fit": True, "source": False},
        4: {"dry": True, "b2_fit": False, "source": False},
    }
    grid = _grid([(1, 10, 2, True), (1, 11, 2, True), (1, 12, 2, False), (1, 13, 2, True),
                  (2, 10, 2, True), (3, 10, 2, True), (4, 10, 2, True)])  # fmt: skip
    b2 = np.full(len(grid["stint_lap"]), 90.0)
    b2[9:12] = np.nan  # (1, 13, 2): NaN despite the fit
    b2[18:21] = np.nan  # race 4: no fit
    b2[6:9] = np.nan  # ineligible origin
    # targets: (1, 10, 2) laps 1 and 3; (1, 11, 2) none; race 2 lap 1; a lap beyond the grid.
    tk = [(1, 10, 2, 1, 91.5), (1, 10, 2, 3, 89.0), (2, 10, 2, 1, 95.0), (1, 10, 2, 9, 92.0)]
    target = {c: np.array([t[i] for t in tk]) for i, c in enumerate(
        ("session_key", "driver_number", "stint_number", "stint_lap", "lap_duration"))}  # fmt: skip
    errors, counts = m6_run.s7_errors(grid, b2, target, sources)
    assert errors == [(1, 10, 2, 1, 1.5), (1, 10, 2, 3, -1.0)]  # actual - forecast
    assert counts == {
        "eligible_origins": 6,
        "eligible_origins_in_non_dry_races": 1,
        "eligible_dry_origins": 5,
        "with_b2_forecast": 3,
        "with_partial_b2_forecast": 0,
        "without_b2_forecast": {"no_b2_fit": 1, "nan_with_b2_fit": 1},
        "with_forecast_in_non_source_races": 1,
        "source_races": 1,
        "source_origins": 2,
        "source_origins_without_clean_target": 1,
        "target_laps_written": 2,
        "source_target_laps_without_grid_row": 1,
    }


# --- development database -------------------------------------------------------------------

# Late-2023 source races (at least 10 earlier dry races): Lusail (9221, stint-length limit,
# mandated stops) and Las Vegas (9189).
SOURCE_RACES_2023 = (9221, 9189)


def _frame():
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        return scoring.origin_frame(acc)
    finally:
        acc.close()


def _t0_of(frame):
    keys = zip(frame["session_key"], frame["driver_number"], frame["stint_number"], strict=True)
    return dict(zip(keys, frame["t0"], strict=True))


@pytest.mark.data
@needs_db
@pytest.mark.parametrize("sk", SOURCE_RACES_2023)
def test_l1_on_2023_source_race_cuts(tmp_path, sk):
    """First and last origin of a 2023 source race: features from the data as known just after
    t0 equal those from the full database (the existing L1 races are early 2023 and 2024)."""
    cfg = origins.OriginConfig.from_config()
    in_race = sorted((t0, o) for o, t0 in _t0_of(_frame()).items() if o[0] == sk)
    for t0, (_, d, k) in (in_race[0], in_race[-1]):
        trunc = truncated_build(DB, tmp_path / f"{sk}_{d}_{k}", t0 + EPS, [sk], allowed_seasons=DEV)
        full = Access("dev", DB_DIR, dev_seasons=DEV)
        short = Access("dev", trunc.parent, dev_seasons=DEV)
        try:
            got = origins.origin_features(AsOf(short), sk, d, k, t0, cfg)
            assert len(got["own_laps"]) == got["n_clean_before"]
            assert got == origins.origin_features(AsOf(full), sk, d, k, t0, cfg), (sk, d, k)
        finally:
            full.close()
            short.close()


def _s7_path(db_dir, frame):
    """The forecast side of the s7 path: the M5 S7 harness (B2 only) and ``b2_history`` of
    every 2023 race, as ``compute_stage_a`` builds them."""
    cfg = origins.OriginConfig.from_config()
    acc = Access("dev", db_dir, dev_seasons=DEV)
    try:
        info = AsOf(acc)
        table = origins.origin_table(info, frame, cfg)
        b2 = B2(nominations=support.nominations(info))
        history_at = harness.real_history_at(info, cfg.first_training_race_lap)
        grid, out = harness.run(table, history_at, [b2], cfg.max_stint_lap)
        races = dict.fromkeys(
            int(sk) for sk, y in zip(table["session_key"], table["season"], strict=True)
            if int(y) == m6_run.S7_SEASON
        )  # fmt: skip
        return grid, out["B2"], baseline_run.b2_history(history_at, b2, races)
    finally:
        acc.close()


@pytest.mark.data
@needs_db
def test_l7_every_2023_window_holds_only_earlier_dry_races():
    """Every 2023 race: its history holds laps of earlier dry races only, all known before the
    race start, and ``b2_history`` counts exactly those races."""
    cfg = origins.OriginConfig.from_config()
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        info = AsOf(acc)
        races = acc.con.sql(
            "SELECT s.session_key, s.date_start, e.dry FROM stg_sessions s "
            "JOIN race_eligibility e USING (session_key) ORDER BY s.date_start"
        ).fetchall()
        with_laps = {r[0] for r in acc.con.sql(
            "SELECT DISTINCT session_key FROM laps_clean WHERE session_name = 'Race' "
            "AND base_reason IS NULL AND lap_number >= 6").fetchall()}  # fmt: skip
        season = [r for r in races if r[1].year == m6_run.S7_SEASON]
        history_at = harness.real_history_at(info, cfg.first_training_race_lap)
        sizes = baseline_run.b2_history(
            history_at, B2(nominations=support.nominations(info)), [r[0] for r in season]
        )
        assert len(season) == 22
        for sk, start, _ in season:
            h = history_at(sk).laps
            earlier_dry = {k for k, s, dry in races if s < start and dry} & with_laps
            assert set(h["session_key"].tolist()) == earlier_dry and sk not in earlier_dry
            assert all(a < start for a in h["available_at"])
            assert sizes[sk]["history_races"] == len(earlier_dry)
        assert sizes[season[0][0]] == {"history_races": 0, "b2_fit": False}
    finally:
        acc.close()


@pytest.mark.data
@needs_db
def test_l2_for_the_2023_path(tmp_path):
    """Records known from the t0 of a Las Vegas 2023 origin on are rewritten: the 2023 B2
    forecasts with t0 <= cut and the history sizes of races started by then stay identical;
    the later Abu Dhabi 2023 forecasts change (the scramble is effective)."""
    frame = _frame()
    t0_of = _t0_of(frame)
    cut = min((t0, o) for o, t0 in t0_of.items() if o[0] == 9189)[0]
    grid, b2, sizes = _s7_path(DB_DIR, frame)
    scrambled = scrambled_copy(DB, tmp_path / "scrambled", cut).parent
    grid2, b2s, sizes2 = _s7_path(scrambled, frame)
    assert all(np.array_equal(grid[c], grid2[c]) for c in ("session_key", "stint_lap"))
    season = grid["season"].astype(int) == m6_run.S7_SEASON
    before = season & np.array([t0 <= cut for t0 in grid["t0"]])
    assert np.isfinite(b2[before]).any()
    assert np.array_equal(b2[before], b2s[before], equal_nan=True)
    started = {int(sk) for sk in grid["session_key"][before]}
    assert {sk: sizes[sk] for sk in started} == {sk: sizes2[sk] for sk in started}
    later = season & (grid["session_key"] == 9197)
    assert not np.array_equal(b2[later], b2s[later], equal_nan=True)
