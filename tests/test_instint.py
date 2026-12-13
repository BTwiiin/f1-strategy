"""In-stint forecast: the forecast-side formulas; the weights fixed in config are those of the
2023 estimate; B2 on the 2024 set equals M5; L1-style (every in-stint lap used is known before
the checkpoint) and L2 (in-stint inputs unchanged when records known from a checkpoint on are
rewritten); the verdict follows the declared rule."""

from pathlib import Path

import numpy as np
import pytest
from scramble import scrambled_copy
from test_dev_data import DB, DB_DIR, DEV, _has_m3

from f1_strategy import config, season_instint
from f1_strategy.data import sql as sqlfiles
from f1_strategy.data.access import Access
from f1_strategy.forecast import instint, scoring
from f1_strategy.forecast.information import AsOf

needs_db = pytest.mark.skipif(not _has_m3(), reason="development database with M3 tables not built")
RACE = 9617  # United States 2024
CUT = (RACE, 1, 2)  # the L2 cut: t_3 of this origin
AVAIL_SQL = Path(__file__).parent / "sql" / "instint_lap_availability.sql"

LAPS = [(2, 100.0), (3, 99.0), (4, 98.0), (5, 97.0)]


def test_naive_is_the_mean_of_the_last_laps():
    assert instint.naive(LAPS, 3) == 98.0


def test_mean_residual_is_observed_minus_b2():
    b2 = {2: 99.0, 3: 99.0, 4: 99.0, 5: 99.0}
    assert instint.mean_residual(LAPS, b2) == pytest.approx((1 + 0 - 1 - 2) / 4)


@needs_db
def test_weights_are_the_2023_estimate():
    """The weight sample is 2023 only, and w_k and n in config are its estimate exactly."""
    cfg = instint.InStintConfig.from_config()
    assert cfg.weight_season == 2023
    c = config.load("model")["instint"]
    for k in (cfg.k, *cfg.k_descriptive):
        w, n = season_instint.weight(k)
        assert (w, n) == (cfg.weights[k], c[f"w{k}_n"])
        assert 0 <= w <= 1


def test_verdict_needs_both_upper_bounds_below_zero():
    def rows(b2, naive):
        return [{"k": 3, "subset": "all", "model": "shift", "diff_vs_b2_upper": b2,
                 "diff_vs_naive_upper": naive}]  # fmt: skip

    assert season_instint.verdict(rows(-0.01, -0.01), 3)["passes"]
    assert not season_instint.verdict(rows(-0.01, 0.0), 3)["passes"]
    assert not season_instint.verdict(rows(0.001, -0.5), 3)["passes"]


@needs_db
def test_b2_on_the_2024_set_equals_m5():
    rows = season_instint.origin_rows(2024, 3)
    assert season_instint.check_m5(rows) == sum(len(r["targets"]) for r in rows) > 0


def _race_origins(db_dir):
    """Checkpoint inputs of the race's origins (scoring side, original database)."""
    acc = Access("dev", db_dir, dev_seasons=DEV)
    try:
        frame = scoring.origin_frame(acc)
        times: dict[tuple, list] = {}
        for sk, d, st, t in acc.con.sql(sqlfiles.load("instint_lap_times")).fetchall():
            if sk == RACE:
                times.setdefault((sk, d, st), []).append(t)
    finally:
        acc.close()
    keys = [tuple(int(frame[c][i]) for c in scoring.KEY)
            for i in np.flatnonzero(frame["session_key"].astype(int) == RACE)]  # fmt: skip
    return keys, times


def _checkpoints(db_dir, keys, times, k=3):
    cfg = instint.InStintConfig.from_config()
    acc = Access("dev", db_dir, dev_seasons=DEV)
    try:
        info = AsOf(acc)
        return {key: instint.checkpoint(info, *key, times.get(key, []), k,
                                        cfg.max_checkpoint_stint_lap) for key in keys}  # fmt: skip
    finally:
        acc.close()


@needs_db
def test_l1_in_stint_laps_are_known_before_the_checkpoint():
    keys, times = _race_origins(DB_DIR)
    cps = {k: v for k, v in _checkpoints(DB_DIR, keys, times).items() if v is not None}
    assert len(cps) > 20
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        for (sk, d, st), (t, laps) in cps.items():
            assert len(laps) >= 3 and laps[-1][0] <= 12
            params = {"s": sk, "d": d, "k": st}
            avail = dict(acc.con.sql(AVAIL_SQL.read_text(), params=params).fetchall())
            assert all(avail[j] < t for j, _ in laps)
    finally:
        acc.close()


@needs_db
def test_l2_in_stint_inputs_ignore_records_known_after_the_checkpoint(tmp_path):
    """Every record known from the cut's t_3 on is rewritten: the checkpoint and in-stint laps
    of every origin of the race with t_3 <= cut are identical; some later origin changes."""
    keys, times = _race_origins(DB_DIR)
    before = _checkpoints(DB_DIR, keys, times)
    cut = before[CUT][0]
    scrambled = scrambled_copy(DB, tmp_path / "s", cut).parent
    after = _checkpoints(scrambled, keys, times)
    early = [k for k, v in before.items() if v is not None and v[0] <= cut]
    late = [k for k, v in before.items() if v is not None and v[0] > cut]
    assert len(early) >= 5 and late
    assert all(after[k] == before[k] for k in early)
    assert any(after[k] != before[k] for k in late)
