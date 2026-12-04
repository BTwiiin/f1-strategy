"""M6-S5 stage helpers: the 2024 round map on the development database, the D27 common-set
check and the exact M5 reproduction check (synthetic). Nothing here runs s5 on real forecasts."""

import numpy as np
import pytest
from test_dev_data import DB_DIR, DEV, _has_m3

from f1_strategy import m6_run
from f1_strategy.data.access import Access


@pytest.mark.data
@pytest.mark.skipif(not _has_m3(), reason="development database with M3 tables not built")
def test_round_map_is_the_full_2024_calendar():
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        rounds = m6_run.round_map(acc)
        start = dict(
            acc.con.sql(
                "SELECT session_key, date_start FROM stg_sessions "
                "WHERE session_name = 'Race' AND year = 2024"
            ).fetchall()
        )
    finally:
        acc.close()
    assert sorted(rounds) == list(range(1, 25))
    assert 9558 in rounds.values()
    dates = [start[rounds[r]] for r in range(1, 25)]
    assert dates == sorted(dates) and len(set(dates)) == 24
    assert sum(r <= 12 for r in rounds) == sum(r >= 13 for r in rounds) == 12


def _rows(n_origins=2, laps=3):
    scored, b2race = [], []
    for o in range(n_origins):
        for j in range(1, laps + 1):
            key = {"session_key": "1", "driver_number": str(o + 1), "stint_number": "2"}
            scored.append({**key, "stint_lap": str(j), "observed": "90.0",
                           "B0": "90.5", "B1": "90.4", "B2": "90.3"})  # fmt: skip
            b2race.append({**key, "stint_lap": str(j), "lap_start": "10", "B2_race": "90.2"})
    return scored, b2race


def test_d27_raises_on_a_missing_or_nonfinite_row(monkeypatch):
    monkeypatch.setattr(m6_run, "COMMON_ORIGINS", 2)
    monkeypatch.setattr(m6_run, "COMMON_TARGET_LAPS", 6)
    scored, b2race = _rows()
    err = m6_run.s5_errors(scored, b2race)
    assert err["B2_race"] == pytest.approx(np.full(6, 0.2))
    with pytest.raises(m6_run.StageError, match="D27"):
        m6_run.s5_errors(scored, b2race[:-1])
    scored[0]["B1"] = "nan"
    with pytest.raises(m6_run.StageError, match="D27"):
        m6_run.s5_errors(scored, b2race)


def test_d27_raises_on_a_different_common_set():
    with pytest.raises(m6_run.StageError, match="expected 598 / 7355"):
        m6_run.s5_errors(*_rows())


def test_reproduction_check_is_exact():
    v = {"estimate": -0.02, "lower": -0.08, "upper": 0.04, "sd": 0.037}
    m5 = {"B1-B0": {str(h): dict(v) for h in (5, 10, 15)}}
    paired = {"B1-B0": {h: dict(v) for h in (5, 10, 15)}}
    m6_run.check_reproduction(paired, m5)
    paired["B1-B0"][15]["sd"] = np.nextafter(0.037, 1.0)
    with pytest.raises(m6_run.StageError, match="B1-B0 h=15 sd") as e:
        m6_run.check_reproduction(paired, m5)
    assert "0.037000000000000005" in str(e.value) and "0.037" in str(e.value)


def _common_set_rows():
    """598 origins / 7,355 target laps in 20 races; start laps cover every band boundary."""
    rng = np.random.default_rng(0)
    starts = [1, 15, 16, 30, 31, 45, 46, 70]
    scored, b2race = [], []
    for o in range(598):
        key = {"session_key": str(100 + o % 20), "driver_number": str(o), "stint_number": "2"}
        start = starts[o % len(starts)]
        for j in range(1, 13 + (o < 179)):  # 179 x 13 + 419 x 12 = 7,355
            obs = 90 + rng.normal()
            fc = {m: repr(obs + rng.normal(0, 0.7)) for m in ("B0", "B1", "B2")}
            scored.append({**key, "stint_lap": str(j), "observed": repr(obs), **fc})
            b2race.append({**key, "stint_lap": str(j), "lap_start": str(start),
                           "B2_race": repr(obs + rng.normal(0, 0.7))})  # fmt: skip
    return scored, b2race


def test_start_bands_partition_the_common_set_and_leave_verdicts_unchanged():
    from f1_strategy.m6_verdict import VerdictSettings

    s = VerdictSettings.from_config()
    s = VerdictSettings(**{**s.__dict__, "n_boot": 50})
    err = m6_run.s5_errors(*_common_set_rows())
    round_ = err["race"] - 99
    before = m6_run.s5_comparisons(err, round_, s)
    blk = m6_run.start_bands(err, s)
    after = m6_run.s5_comparisons(err, round_, s)
    assert before == after
    assert blk["label"] == "descriptive (D42): not a D9 test, not counted in D43"
    bands = blk["bands"]
    assert list(bands) == ["1-15", "16-30", "31-45", "46+"]
    assert sum(b["origins"] for b in bands.values()) == 598
    assert sum(b["target_laps"] for b in bands.values()) == 7355
    m = err["lap_start"] >= 46
    k = err["stint_lap"][m] <= 10
    ref = m6_run.metrics.paired_mae_difference(
        err["B2"][m][k], err["B1"][m][k], err["race"][m][k], 50, s.seed, s.ci_level
    )
    assert bands["46+"]["paired"]["B2-B1"][10] == ref
    assert bands["46+"]["mae"]["B0"][10] == np.mean(err["B0"][m][k])
