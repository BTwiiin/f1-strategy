"""L14b on the development database: for GBM training rows, rewriting every record available
at or after the row's own checkpoint (D31: the stint start; stint 1: the race start) leaves the
row's S11 features unchanged. Declared exception: F1 of a stint-1 row is read at its first
lap's start, after the checkpoint (T1 contract, D33 notes, S11), so it is not compared there.
No GBM is fitted on real data.

Floats are compared at a relative tolerance of 1e-12: ``features.long_run_slope`` (locked at
s11c) reads practice laps without an order, and the rewritten copy returns the same rows in
another order, which changes the OLS slope in its last bits. Leakage changes values, not bits."""

import math
from datetime import timedelta
from pathlib import Path

import duckdb
import pytest
from scramble import scrambled_copy
from test_dev_data import DB, DB_DIR, DEV, _has_m3

from f1_strategy.data.access import Access
from f1_strategy.forecast import features as ft
from f1_strategy.forecast.information import AsOf

SQL = Path(__file__).parent / "sql" / "rewrite_feature_sources.sql"
CFG = ft.FeatureConfig.from_config()
RACE, MEETING = 9523, 1236  # Monaco 2024
needs_db = pytest.mark.skipif(not _has_m3(), reason="development database with M3 tables not built")


def _rewritten(tmp: Path, t) -> Access:
    db = scrambled_copy(DB, tmp, t)
    con = duckdb.connect(str(db))
    try:
        con.sql("SET TimeZone = 'UTC'")
        con.execute("SET VARIABLE t = ?::TIMESTAMPTZ", [t])
        con.sql(SQL.read_text())
    finally:
        con.close()
    return Access("dev", db.parent, dev_seasons=DEV)


def _same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(
        math.isclose(a[c], b[c], rel_tol=1e-12)
        if isinstance(a[c], float) and isinstance(b[c], float)
        else a[c] == b[c]
        for c in a
    )


def _row_features(info, d, k, t, fitted_at, code):
    """As stage_s11a and stage_s11b compute a training row."""
    wk = ft.weekends(info)[MEETING]
    f1 = ft.f1(info, RACE, d, k, fitted_at) if k >= 2 else {}  # declared F1 exception (k = 1)
    return {**f1, **ft.f4(info, RACE, t, CFG), **ft.f5(info, RACE, d, t, CFG),
            **ft.f6(info, wk, d, code, t, CFG)}  # fmt: skip


@pytest.mark.data
@needs_db
def test_l14b_training_row_features_from_records_before_the_checkpoint(tmp_path):
    from datetime import UTC, datetime

    far = datetime(2100, 1, 1, tzinfo=UTC)
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    info = AsOf(acc)
    try:
        race_start = info.race_start(RACE)
        starts = ft.stint_starts(info, RACE, far)
        code = {(d, k): c for d, k, c in info.as_of("stints_clean", far, RACE)
                .project("driver_number, stint_number, compound_code").fetchall()}  # fmt: skip
        stint1 = min(key for key in starts if key[1] == 1)
        stint2 = min(key for key in starts if key[1] == 2 and starts[key] is not None)
        changed = 0
        for d, k in (stint1, stint2):
            t = ft.training_checkpoint(k, race_start, starts[(d, k)])
            fitted_at = starts[(d, k)]
            other = _rewritten(tmp_path / f"{d}_{k}", t)
            try:
                got = _row_features(AsOf(other), d, k, t, fitted_at, code[(d, k)])
                assert _same(got, _row_features(info, d, k, t, fitted_at, code[(d, k)])), (d, k)
                later = t + timedelta(minutes=10)
                changed += not _same(
                    _row_features(AsOf(other), d, k, later, fitted_at, code[(d, k)]),
                    _row_features(info, d, k, later, fitted_at, code[(d, k)]),
                )
            finally:
                other.close()
        assert changed > 0  # the rewrite is effective after the checkpoint
    finally:
        acc.close()


def test_s12_size_override_and_the_neutral_null_variant():
    from dataclasses import replace

    from f1_strategy import config, m6_run
    from f1_strategy.synthetic import gbm_check

    assert config.load("model")["gbm_check"]["team_degradation_sd"] == 0.02  # locked value
    assert m6_run.S12_TEAM_DEGRADATION_SD == 0.04  # D21 override (D31 notes)
    chk = replace(gbm_check.GBMCheckConfig.from_config(), team_degradation_sd=0.04)
    assert gbm_check.variant_teams(chk, "null").degradation_sd == 0.0
    assert gbm_check.variant_teams(chk, "team").degradation_sd == 0.04
    assert gbm_check.variant_teams(chk, "team").pattern_seed == 10000
