"""T1 origin table (M5) on the development database: reproduction of the M3 origin counts,
L1 (origin table unchanged when built from data truncated at t0) on real races and L5
(target lap and tyre age depend only on the stint start). Skipped when the database is
absent."""

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from prefix import truncated_build
from test_dev_data import DB, DB_DIR, DEV, _has_m3

from f1_strategy import config
from f1_strategy.analysis import eda, load
from f1_strategy.data import quality, sql
from f1_strategy.data.access import Access
from f1_strategy.forecast import harness, origins, scoring, support
from f1_strategy.forecast.information import AsOf
from f1_strategy.simulation.support import a_max

pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not _has_m3(), reason="development database with M3 tables not built"),
]
EPS = timedelta(microseconds=1)
N1_RESULTS = Path(__file__).parents[1] / "notebooks" / "results" / "N1.json"


@pytest.fixture(scope="module")
def table():
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        frame = scoring.origin_frame(acc)
        yield frame, origins.origin_table(AsOf(acc), frame)
    finally:
        acc.close()


def _dry_sessions():
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        return {
            r[0]
            for r in acc.con.sql("SELECT session_key FROM race_eligibility WHERE dry").fetchall()
        }
    finally:
        acc.close()


def test_eligible_origins_reproduce_m3(table):
    """The as-of eligibility equals M3's coverage report (reports/laps_dev.md) origin by
    origin, apart from superseded empty stints, which are not origins."""
    _, t = table
    dry = _dry_sessions()
    ours = {
        (sk, d, k)
        for sk, d, k, e in zip(
            t["session_key"], t["driver_number"], t["stint_number"], t["eligible"], strict=True
        )
        if e and sk in dry
    }
    con = quality._connect(DB)
    try:
        sql.run(con, "report_setup")
        m3 = set(
            con.sql(
                "SELECT session_key, driver_number, stint_number FROM origins WHERE eligible"
            ).fetchall()
        )
        by_season = dict(
            con.sql("SELECT season, count(*) FROM origins WHERE eligible GROUP BY 1").fetchall()
        )
    finally:
        con.close()
    # M3 also counted three empty stints superseded on the same out-lap (no targets).
    assert m3 - ours == {(7787, 22, 3), (7787, 24, 2), (7787, 81, 3)}
    assert ours <= m3
    # Restart-lap erratum (data_quality.md): 9496/77 from lap 7 lost a clean lap and is
    # ineligible. Tyre-passage erratum: 20 eligible 2023 and 40 eligible 2024 origins were pit
    # passages on the same set; 9496/77 is stint 2 from lap 7 and stint 3 from lap 23 since its
    # lap-1 red-flag passage joined stint 1.
    assert by_season == {2023: 633, 2024: 613}
    assert (9496, 77, 2) not in ours | m3 and (9496, 77, 3) in ours  # same key types


# L1 races and the hard cases each one exercises (origins as session, driver, stint):
# - Australia 2023 (7787): shifted boundaries after red flags; an origin whose out-lap also
#   starts a superseded empty stint (22, 4); a shifted set that a red-flag pit passage
#   continued (20, 2; stint 3 before the tyre-passage erratum); a lap deletion before t0.
# - Monaco 2023 (9094): shifted boundaries, wet transition, a deletion.
# - Austria 2023 (9118): track-limit deletions changing the clean-lap count and B0 window
#   (no deletion in 2023-2024 flips eligibility itself; these change its input).
# - Japan 2024 (9496): red flag on lap 1, so few laps known at early origins; a deletion.
# - Qatar 2024 (9655): VSC upgraded to SC, several stops in one neutralisation, the safety
#   car through the pit lane inside (81, 2); a deletion.
# Stint numbers count tyre sets (tyre-passage erratum): 9118/44/2, 9118/22/3 and 9496/11/2
# were stints 3, 4 and 3 before it; the safety car led the field through the pit lane on
# lap 2 at Austria and the field passed it under the lap-1 red flag at Japan.
L1_ORIGINS = {
    7787: [(1, 2), (20, 2), (22, 4), (1, 3)],
    9094: [(23, 2)],
    9118: [(44, 2), (22, 3)],
    9496: [(11, 2)],
    9655: [(81, 2)],
}


def test_l1_prefix_invariance_on_real_races(table, tmp_path):
    """The targeted origins above plus the first and last origin of each race: features from
    the data as known just after t0 equal those from the full database."""
    frame, _ = table
    cfg = origins.OriginConfig.from_config()
    t0_of = {
        (sk, d, k): t0
        for sk, d, k, t0 in zip(frame["session_key"], frame["driver_number"],
                                frame["stint_number"], frame["t0"], strict=True)
    }  # fmt: skip
    for sk, targeted in L1_ORIGINS.items():
        in_race = sorted((t0, d, k) for (s, d, k), t0 in t0_of.items() if s == sk)
        cases = {(d, k) for d, k in targeted} | {in_race[0][1:], in_race[-1][1:]}
        for d, k in sorted(cases):
            t0 = t0_of[(sk, d, k)]
            trunc = truncated_build(
                DB, tmp_path / f"{sk}_{d}_{k}", t0 + EPS, [sk], allowed_seasons=DEV
            )
            full, short = (
                Access("dev", DB_DIR, dev_seasons=DEV),
                Access("dev", trunc.parent, dev_seasons=DEV),
            )
            try:
                got = origins.origin_features(AsOf(short), sk, d, k, t0, cfg)
                # B2's driver-level laps (own_laps) are part of the comparison.
                assert len(got["own_laps"]) == got["n_clean_before"]
                assert got == origins.origin_features(AsOf(full), sk, d, k, t0, cfg), (sk, d, k)
            finally:
                full.close()
                short.close()


def test_l1_cases_exercise_shifted_empty_and_deleted_laps(table):
    """Guard the case list: it must contain a shifted boundary, an origin whose out-lap also
    starts a superseded empty stint, and origins whose clean-lap count is reduced by a
    deletion before t0."""
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        keys = [(sk, d, k) for sk, cases in L1_ORIGINS.items() for d, k in cases]
        rows = acc.con.sql(
            "SELECT session_key, driver_number, stint_number, boundary_source, lap_start, "
            "lap_end < lap_start FROM stints_clean WHERE session_name = 'Race'"
        ).fetchall()
        info = {(sk, d, k): (src, start, empty) for sk, d, k, src, start, empty in rows}
        assert any(info[c][0] == "shifted" for c in keys)
        prev = [(c, (c[0], c[1], c[2] - 1)) for c in keys]
        assert any(p in info and info[p][2] and info[p][1] == info[c][1] for c, p in prev)
        frame, t = table
        n_asof = {
            (sk, d, k): n
            for sk, d, k, n in zip(t["session_key"], t["driver_number"], t["stint_number"],
                                   t["n_clean_before"], strict=True)
        }  # fmt: skip
        t0_of = dict(
            zip(
                zip(
                    frame["session_key"], frame["driver_number"], frame["stint_number"], strict=True
                ),
                frame["t0"],
                strict=True,
            )
        )
        reduced = 0
        for c in keys:
            raw = acc.con.sql(
                "SELECT count(*) FROM laps_clean WHERE session_key = $s AND driver_number = $d "
                "AND base_reason IS NULL AND available_at < $t",
                params={"s": c[0], "d": c[1], "t": t0_of[c]},
            ).fetchall()[0][0]
            reduced += raw > n_asof[c]
        assert reduced >= 5
    finally:
        acc.close()


def test_l3_fitted_set_on_every_real_origin(table):
    """(a) Stint k + 1 is unknown at the t0 of stint k. (b) No fitted stint is known before
    its t0. Superseded empty stints, where (a) would fail, are not origins."""
    frame, _ = table
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        keys = ("session_key", "driver_number", "stint_number", "t0")
        for sk, d, k, t0 in zip(*(frame[c] for c in keys), strict=True):
            sk, d, k = int(sk), int(d), int(k)
            assert acc.fitted_set(sk, d, k, t0 - EPS) is None, (sk, d, k)
            assert acc.fitted_set(sk, d, k, t0)["stint_number"] == k
            assert acc.fitted_set(sk, d, k + 1, t0) is None, (sk, d, k)
    finally:
        acc.close()


def test_no_origin_is_an_empty_stint_or_shares_t0(table):
    """No origin's stint ends before it starts, and no driver has two origins at one t0
    (the shared-t0 cases at Melbourne and Monaco 2023 are superseded empty stints)."""
    frame, _ = table
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        empty = set(
            acc.con.sql(
                "SELECT session_key, driver_number, stint_number FROM stints_clean "
                "WHERE session_name = 'Race' AND lap_end < lap_start"
            ).fetchall()
        )
    finally:
        acc.close()
    keys = list(
        zip(frame["session_key"], frame["driver_number"], frame["stint_number"], strict=True)
    )
    assert len(empty) >= 7 and not empty & set(keys)
    at_t0 = list(zip(frame["session_key"], frame["driver_number"], frame["t0"], strict=True))
    assert len(set(at_t0)) == len(at_t0)


def test_l5_target_laps_match_the_recorded_stint_laps(table):
    """Race lap and tyre age of every target follow from the start lap and initial age."""
    _, t = table
    cfg = origins.OriginConfig.from_config()
    con = quality._connect(DB)
    try:
        rows = con.sql(
            "SELECT session_key, driver_number, stint_number, stint_lap, lap_number, tyre_age "
            "FROM laps_final WHERE session_name = 'Race' AND stint_lap <= $m",
            params={"m": cfg.max_stint_lap},
        ).fetchall()
    finally:
        con.close()
    index = {
        (sk, d, k): (ls, a)
        for sk, d, k, ls, a in zip(t["session_key"], t["driver_number"], t["stint_number"],
                                   t["lap_start"], t["tyre_age_at_start"], strict=True)
    }  # fmt: skip
    checked = 0
    for sk, d, k, j, lap, age in rows:
        if (sk, d, k) in index:
            ls, a0 = index[(sk, d, k)]
            exp_lap, exp_age = origins.target_laps(ls, a0, cfg.max_stint_lap)
            assert (lap, age) == (exp_lap[j - 1], exp_age[j - 1]), (sk, d, k, j)
            checked += 1
    assert checked > 10_000


def test_race_index_skips_the_cancelled_race():
    """2023 scheduled 23 races and cancelled one: its races are numbered 1..22, 2024 1..24."""
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        rows = origins._Schedule(AsOf(acc)).row.values()
    finally:
        acc.close()
    for season, n in ((2023, 22), (2024, 24)):
        assert sorted(r["race_index"] for r in rows if r["season"] == season) == list(
            range(1, n + 1)
        )


def test_unsupported_origins_in_2024(table):
    """Support counts and the per-origin flag only (no forecasts): three eligible 2024
    dry-race origins are on a C-code unsupported in their race's training window, all C5
    (SOFT), which has history there but fewer than 10 stints at every tyre age."""
    _, t = table
    dry = _dry_sessions()
    keep = np.array(
        [y == 2024 and e and sk in dry for y, e, sk in zip(t["season"], t["eligible"],
                                                         t["session_key"], strict=True)]
    )  # fmt: skip
    sub = {c: v[keep] for c, v in t.items()}
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        info = AsOf(acc)
        cfg = origins.OriginConfig.from_config()
        history_at = harness.real_history_at(info, cfg.first_training_race_lap)
        ref = config.load("model")["tyre"]["reference_age"]
        flags = support.unsupported_origins(sub, history_at, ref, support.thresholds())
        noms = support.nominations(info)
    finally:
        acc.close()
    keys = zip(sub["session_key"], sub["driver_number"], sub["stint_number"], strict=True)
    flagged = {k for k, f in zip(keys, flags, strict=True) if f}
    # Restart-lap erratum (data_quality.md): 9496/77 from lap 7 (stint 2) is no longer
    # eligible; tyre-passage erratum: 40 eligible dry 2024 origins were pit passages.
    assert keep.sum() == 613 and flags.sum() == 3
    assert (9496, 77, 2) not in set(
        zip(sub["session_key"], sub["driver_number"], sub["stint_number"], strict=True)
    )
    assert flagged == {(9515, 14, 4), (9523, 18, 3), (9523, 24, 2)}
    assert set(sub["compound_code"][flags]) == {"C5"} and set(sub["compound"][flags]) == {"SOFT"}
    assert noms[9515]["SOFT"] == noms[9523]["SOFT"] == "C5"


def test_support_counting_reproduces_n1_walk_forward():
    """The support counting of the forecast side, fed N1's sample (clean race laps of all
    earlier races, final classification, reference age 3), reproduces N1's A_max for every
    2024 training window and C-code (notebooks/results/N1.json), apart from the recorded
    tyre-passage erratum change: C2 is 45, not 46, in every window (Melbourne 2023 tyre ages,
    data_quality.md)."""
    n1 = json.loads(N1_RESULTS.read_text())["walk_forward_a_max"]
    acc = load.open_dev(DB_DIR)
    try:
        laps = load.race_laps(acc)
    finally:
        acc.close()
    windows = sorted(
        {(t, sk) for t, sk, y in zip(laps["race_start"], laps["session_key"], laps["season"],
                                     strict=True) if y == 2024}
    )  # fmt: skip
    th = support.thresholds()
    got = {c: [] for c in n1}
    for t, _ in windows:
        m = laps["clean"] & (laps["race_start"] < t)
        prof = support.profile(
            laps["compound_code"][m], laps["tyre_age"][m], eda.stint_key(laps)[m],
            laps["session_key"][m], reference_age=3,
        )  # fmt: skip
        for c in n1:
            got[c].append(a_max(prof, c, th) or 0)
    assert len(windows) == 24 and n1["C2"] == [46] * 24
    assert got == {**n1, "C2": [45] * 24}
