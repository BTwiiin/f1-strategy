"""2024 model comparison (docs/protocol_change.md): the feature adapter returns the S11 CSV
values, and L2 on a real cut for the GAM and for the GBM with every feature group (forecasts
of origins with t0 <= cut unchanged when every record known from the cut on is rewritten).
No target is read."""

import csv
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pytest
from scramble import scrambled_copy
from test_dev_data import DB, DB_DIR, DEV, _has_m3

from f1_strategy import m6_run
from f1_strategy.compare_2024 import FEATURE_CSVS, GROUPS, FeatureTable, encode, race_order
from f1_strategy.data.access import Access
from f1_strategy.forecast import features as ft
from f1_strategy.forecast import harness, origins, scoring, support
from f1_strategy.forecast.gam import GAM
from f1_strategy.forecast.gbm import GBM
from f1_strategy.forecast.information import AsOf

ALL = tuple(c for cols in GROUPS.values() for c in cols)
FEATURE_SQL = Path(__file__).parent / "sql" / "scramble_features_after.sql"
needs_csv = pytest.mark.skipif(
    not all(p.exists() for ps in FEATURE_CSVS.values() for p in ps),
    reason="S11 feature CSVs not built",
)


def test_encode():
    assert np.isnan(encode(None)) and np.isnan(encode(""))
    assert encode(True) == 1.0 and encode("False") == 0.0
    assert [encode(c) for c in ("SOFT", "MEDIUM", "HARD")] == [0.0, 1.0, 2.0]
    assert encode("-0.25") == -0.25 and encode(3) == 3.0


def test_missing_key_gives_nan_and_duplicates_are_refused():
    row = {"session_key": 1, "driver_number": 2, "stint_number": 3, "quali_gap": "0.5"}
    t = FeatureTable([row], [], ("quali_gap",))
    grid = {"session_key": np.array([1, 1]), "driver_number": np.array([2, 2]),
            "stint_number": np.array([3, 4])}  # fmt: skip
    assert t.forecast(grid)[0, 0] == 0.5 and np.isnan(t.forecast(grid)[1, 0])
    assert t.training(grid).shape == (2, 1) and np.isnan(t.training(grid)).all()
    with pytest.raises(ValueError, match="duplicate"):
        FeatureTable([row, row], [], ("quali_gap",))


def _csv_rows(kind):
    out = {}
    for path in FEATURE_CSVS[kind]:
        with path.open() as f:
            for r in csv.DictReader(f):
                out.setdefault((int(r["session_key"]), int(r["driver_number"]),
                                int(r["stint_number"])), {}).update(r)  # fmt: skip
    return out


@needs_csv
@pytest.mark.parametrize("kind", ["origins", "training"])
def test_adapter_returns_the_csv_values(kind):
    rows = _csv_rows(kind)
    keys = sorted(rows)
    # First, last, and rows with a missing value, a hard qualifying compound and an ATA weekend.
    pick = {keys[0], keys[-1]}
    for want in ({"gap_ahead_s": ""}, {"long_run_slope": ""}, {"quali_compound": "HARD"},
                 {"ata": "True"}, {"position_change": ""}):  # fmt: skip
        pick.add(next(k for k in keys if all(rows[k][c] == v for c, v in want.items())))
    pick = sorted(pick)
    table = FeatureTable.from_csv(ALL)
    # Training laps: several laps per stint, in an order unlike the CSV's.
    laps = [k for k in pick for _ in range(3)][::-1]
    cols = {c: np.array([k[i] for k in laps]) for i, c in enumerate(scoring.KEY)}
    got = table.training(cols) if kind == "training" else table.forecast(cols)
    for k, g in zip(laps, got, strict=True):
        want = np.array([encode(rows[k][c]) for c in ALL])
        np.testing.assert_array_equal(g, want)
    assert np.isnan(got).any()  # missing stays missing
    by_group = FeatureTable.from_csv(GROUPS["F6"])
    f6 = by_group.training(cols) if kind == "training" else by_group.forecast(cols)
    np.testing.assert_array_equal(f6, got[:, [ALL.index(c) for c in GROUPS["F6"]]])


# --- L2 on a real cut -------------------------------------------------------------------------

CUT = (9655, 81, 2)  # Qatar 2024 (as in tests/test_forecast_harness_dev.py)
needs_db = pytest.mark.skipif(not _has_m3(), reason="development database with M3 tables not built")


def _feature_table(info, frame, at: datetime) -> FeatureTable:
    """Every feature column recomputed from ``info`` as the S11 stages compute it, with the
    training stints enumerated as known at ``at`` (the S11 stage enumerates them in
    retrospect, which a scrambled copy changes wholesale)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(m6_run, "S11_FAR", at.isoformat())
        rows = m6_run.s11_rows(info, frame)
    cfg = ft.FeatureConfig.from_config()
    weeks = ft.weekends(info)
    for r in rows["origins"] + rows["training"]:
        sk, d, k, t = r["session_key"], r["driver_number"], r["stint_number"], r["t"]
        wk = weeks[r["meeting_key"]]
        r.update(ft.f1(info, sk, d, k, r["fitted_at"]) if r["fitted_at"] is not None
                 else dict.fromkeys(ft.F1_COLUMNS))  # fmt: skip
        if t is None:
            r.update({**dict.fromkeys(ft.F4_COLUMNS + ft.F5_COLUMNS + ft.F6_COLUMNS),
                      "ata": (wk.season, wk.name) in ft.ATA_MEETINGS})  # fmt: skip
            continue
        code = r.get("training_code")
        if code is None:
            fit = info.fitted_set(sk, d, k, t)
            code = None if fit is None else fit["compound_code"]
        r.update({**ft.f4(info, sk, t, cfg), **ft.f5(info, sk, d, t, cfg),
                  **ft.f6(info, wk, d, code, t, cfg)})  # fmt: skip
    return FeatureTable(rows["origins"], rows["training"], ALL)


def _run(db_dir, frame):
    cfg = origins.OriginConfig.from_config()
    acc = Access("dev", db_dir, dev_seasons=DEV)
    try:
        info = AsOf(acc)
        table = origins.origin_table(info, frame, cfg)
        feats = _feature_table(info, frame, info.race_start(CUT[0]))
        noms = support.nominations(info)
        gbm = GBM(nominations=noms, race_order=race_order(info), features=feats, name="GBM+all")
        ms = [GAM(nominations=noms), gbm]
        history_at = harness.real_history_at(info, cfg.first_training_race_lap)
        grid, out = harness.run(table, history_at, ms, cfg.max_stint_lap)
        return grid, out, feats
    finally:
        acc.close()


def _scrambled(tmp_path, t: datetime):
    path = scrambled_copy(DB, tmp_path / "scrambled", t)
    con = duckdb.connect(str(path))
    try:
        con.sql("SET TimeZone = 'UTC'")
        con.execute("SET VARIABLE t = ?::TIMESTAMPTZ", [t])
        con.sql(FEATURE_SQL.read_text())
    finally:
        con.close()
    return path.parent


@pytest.fixture(scope="module")
def l2(tmp_path_factory):
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        frame = scoring.origin_frame(acc)
        sched = origins._Schedule(AsOf(acc)).row
    finally:
        acc.close()
    cut_race = sched[CUT[0]]
    nxt = next(sk for sk, r in sched.items() if (r["season"], r["race_index"])
               == (cut_race["season"], cut_race["race_index"] + 1))  # fmt: skip
    keep = np.isin(frame["session_key"].astype(int), [CUT[0], nxt])
    frame = {c: v[keep] for c, v in frame.items()}
    keys = zip(frame["session_key"], frame["driver_number"], frame["stint_number"], strict=True)
    t = dict(zip(keys, frame["t0"], strict=True))[CUT]
    base = _run(DB_DIR, frame)
    other = _run(_scrambled(tmp_path_factory.mktemp("l2"), t), frame)
    return t, nxt, base, other


@pytest.mark.data
@pytest.mark.slow
@needs_db
@pytest.mark.parametrize("model", ["GAM", "GBM+all"])
def test_l2_forecasts_ignore_records_known_after_the_cut(l2, model):
    t, nxt, (grid, out, _), (_, other, _) = l2
    before = np.array([t0 <= t for t0 in grid["t0"]])
    later = grid["session_key"].astype(int) == nxt
    assert np.isfinite(out[model][before]).any()  # not vacuous
    assert np.array_equal(out[model][before], other[model][before], equal_nan=True)
    assert not np.array_equal(out[model][later], other[model][later], equal_nan=True)


@pytest.mark.data
@pytest.mark.slow
@needs_db
def test_l2_feature_rows_before_the_cut_are_unchanged_and_the_scramble_reaches_them(l2):
    t, _, (grid, _, feats), (_, _, other) = l2
    assert feats._training  # training rows enumerated as of the cut race start
    assert feats._training.keys() == other._training.keys()
    keys = list(feats._training)
    cols = {c: np.array([k[i] for k in keys]) for i, c in enumerate(scoring.KEY)}
    np.testing.assert_array_equal(feats.training(cols), other.training(cols))
    before = np.array([t0 <= t for t0 in grid["t0"]])
    part = {c: grid[c][before] for c in scoring.KEY}
    np.testing.assert_array_equal(feats.forecast(part), other.forecast(part))
    # Origins after the cut: F1, F4 and F5 read records the scramble rewrote. F6 reads only
    # practice and qualifying, which ended before the cut.
    after = {c: grid[c][~before] for c in scoring.KEY}
    a, b = feats.forecast(after), other.forecast(after)
    for g in ("F1", "F4", "F5"):
        idx = [ALL.index(c) for c in GROUPS[g]]
        assert not np.array_equal(a[:, idx], b[:, idx], equal_nan=True), g


@pytest.mark.data
@pytest.mark.slow
@needs_db
@needs_csv
def test_recomputed_features_match_the_csvs(l2):
    """The adapter's CSVs are the features the S11 rules give on the current database."""
    _, _, (grid, _, feats), _ = l2
    csv_table = FeatureTable.from_csv(ALL)
    part = {c: grid[c] for c in scoring.KEY}
    np.testing.assert_array_equal(feats.forecast(part), csv_table.forecast(part))
    keys = list(feats._training)
    cols = {c: np.array([k[i] for k in keys]) for i, c in enumerate(scoring.KEY)}
    np.testing.assert_array_equal(feats.training(cols), csv_table.training(cols))
