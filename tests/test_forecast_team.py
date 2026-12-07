"""F3 gate (D35): known-answer tests on synthetic laps (dev seeds >= 1000; a small simulator
here, not the generator), the gate-rule mechanics, and the lineage table with L12 on the
development database (team names only: no laps, no estimates)."""

import csv
import shutil
from datetime import timedelta

import duckdb
import numpy as np
import pytest
from test_dev_data import DB, DEV, _has_m3

from f1_strategy.data.access import Access
from f1_strategy.forecast import team
from f1_strategy.forecast.information import AsOf
from f1_strategy.forecast.team import GateConfig, GateError, LineageError

CFG = GateConfig.from_config()
REF = CFG.reference_age
CODES = ("C1", "C2", "C3")
D = {"C1": 0.03, "C2": 0.05, "C3": 0.08}
DELTA = {"C1": 0.0, "C2": -0.4, "C3": -0.8}
G = 0.06
needs_db = pytest.mark.skipif(not _has_m3(), reason="development database with M3 tables not built")


def simulate(seed, tau=0.0, noise=0.39, races=20, teams=10, race_laps=55, shifts=None):
    """B2-form training laps (race lap >= 6) with a tyre-age slope shift per team x C-code
    drawn N(0, tau^2): 2 drivers per team, 2 stints per driver on rotating C-codes."""
    rng = np.random.default_rng(seed)
    if shifts is None:
        shifts = {(f"t{t}", c): rng.normal(0, tau) for t in range(teams) for c in CODES}
    out = {f: [] for f in team.LAP_FIELDS}
    for r in range(races):
        for dvr in range(2 * teams):
            tm, mu = f"t{dvr // 2}", 90 + rng.normal(0, 0.5)
            stop = int(rng.integers(18, 38))
            for k, (lo, hi) in enumerate(((1, stop), (stop + 1, race_laps))):
                c = CODES[(dvr + k + r) % 3]  # every team runs every C-code in every race
                lap = np.arange(max(lo, 6), hi + 1)
                age = lap - lo + 1
                y = mu + DELTA[c] + (D[c] + shifts[(tm, c)]) * (age - REF) - G * lap
                y = y + rng.normal(0, noise, lap.size) if noise else y
                for f, v in (("race", r), ("driver", dvr), ("stint", k), ("team", tm),
                             ("compound", c)):  # fmt: skip
                    out[f].append(np.full(lap.size, v))
                out["age"].append(age)
                out["lap"].append(lap)
                out["y"].append(y)
    laps = {f: np.concatenate(v) for f, v in out.items()}
    return laps, list(range(races)), shifts


def _centred(laps, shifts, cells):
    """True shifts minus their lap-weighted mean per C-code over ``cells`` (the reference)."""
    n = {c: int(np.sum((laps["team"] == c[0]) & (laps["compound"] == c[1]))) for c in cells}
    out = {}
    for code in CODES:
        own = [c for c in cells if c[1] == code]
        mean = sum(n[c] * shifts[c] for c in own) / sum(n[c] for c in own)
        out |= {c: shifts[c] - mean for c in own}
    return out


def _half(laps, races):
    sel = np.isin(laps["race"], races)
    h = {f: v[sel] for f, v in laps.items()}
    h["group"] = np.array([f"{r}:{d}" for r, d in zip(h["race"], h["driver"], strict=True)])
    return h


# --- (a) noise-free recovery -----------------------------------------------------------------


def test_noise_free_fit_recovers_the_centred_shifts_and_pooled_slope():
    laps, races, shifts = simulate(1000, tau=0.03, noise=0.0, races=6)
    h = _half(laps, races)
    cells = sorted(shifts)
    fit = team.fit_half(
        h["group"], h["compound"], h["age"], h["lap"], h["y"], h["team"], cells, REF, CFG.huber_k
    )
    true = _centred(h, shifts, cells)
    for c in cells:
        assert fit.shifts[c] == pytest.approx(true[c], abs=1e-9)
    for code in CODES:
        own = [c for c in cells if c[1] == code]
        n = np.array([fit.laps[c] for c in own])
        assert fit.d[code] == pytest.approx(
            D[code] + n @ [shifts[c] for c in own] / n.sum(), abs=1e-9
        )
        assert n @ [fit.shifts[c] for c in own] == pytest.approx(0, abs=1e-9)
    assert fit.g == pytest.approx(G, abs=1e-9)


def test_noise_free_tau2_is_the_covariance_of_the_true_centred_shifts():
    laps, races, shifts = simulate(1001, tau=0.03, noise=0.0, races=12)
    res = team.run(laps, races, CFG, samples=3)
    cells = [(c["team"], c["code"]) for c in res["cells"]]
    assert len(cells) == 30 and not res["dropped"]  # the identity needs every cell
    first, second = team.split_halves(races)
    a = _centred(_half(laps, first), shifts, cells)
    b = _centred(_half(laps, second), shifts, cells)
    expect = np.cov([a[c] for c in cells], [b[c] for c in cells], ddof=1)[0, 1]
    assert res["tau2_team_unclipped"] == pytest.approx(expect, abs=1e-12)


# --- (b) estimator bias ----------------------------------------------------------------------


@pytest.mark.parametrize("tau2", [0.0, 0.0004])
def test_covariance_estimator_is_unbiased(tau2):
    rng = np.random.default_rng(1002)
    reps, k, se = 4000, 30, 0.01
    est = np.empty(reps)
    for i in range(reps):
        theta = rng.normal(0, np.sqrt(tau2), k)
        est[i] = team.tau2_unclipped(theta + rng.normal(0, se, k), theta + rng.normal(0, se, k))
    assert abs(est.mean() - tau2) < 3 * est.std(ddof=1) / np.sqrt(reps)
    if tau2 == 0:
        assert 0.45 < np.mean(est <= 0) < 0.55


def test_d3_estimator_matches_the_analysis_function():
    from f1_strategy.analysis import stats

    rng = np.random.default_rng(1007)
    x = [rng.normal(0, 0.02, 25) for _ in range(2)] + [rng.uniform(0, 1e-4, 25) for _ in range(2)]
    assert team.pooled_edition_variance(*x) == stats.pooled_edition_variance(*x)


# --- (c) the gate end to end -----------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize(("tau", "admitted"), [(0.0, False), (0.05, True)])
def test_gate_closes_without_and_opens_with_a_team_effect(tau, admitted):
    laps, races, _ = simulate(1003, tau=tau, races=12)
    res = team.run(laps, races, CFG, samples=100)
    assert (res["verdict"] == "admitted") is admitted
    assert not res["failed_draws"]


# --- (d) rule mechanics ----------------------------------------------------------------------


@pytest.mark.parametrize(("zeros", "admitted"), [(50, True), (51, False)])
def test_q05_rule_with_floored_draws(zeros, admitted):
    draws = np.concatenate([np.zeros(zeros), np.linspace(1e-6, 1e-3, 1000 - zeros)])
    rule = team.gate_rule(draws, 0.05)
    assert rule["admitted"] is admitted and rule["zero_draws"] == zeros


def test_failed_draws_count_as_zero():
    """A draw in which a fixed cell is absent leaves its code with one cell: no covariance."""
    laps, races, _ = simulate(1004, noise=0.0, races=4)
    per_race = [team._split_by_race(_half(laps, r)) for r in team.split_halves(races)]
    without_t1 = {f: v[per_race[0][0]["team"] != "t1"] for f, v in per_race[0][0].items()}
    cells = [("t0", "C1"), ("t1", "C1")]
    tau2, why, _ = team._draw(({0: without_t1}, per_race[1]), ([0, 0], [2, 2]), cells, CFG)
    assert tau2 == 0.0 and why == "fewer_than_2_cells"


def test_cell_selection_reasons():
    a = {("t0", "C1"): 3, ("t1", "C1"): 3, ("t2", "C1"): 2, ("t3", "C2"): 5, ("t4", "C3"): 4}
    b = {("t0", "C1"): 4, ("t1", "C1"): 3, ("t2", "C1"): 3, ("t3", "C2"): 5}
    inc, drop = team.select_cells(a, b, 3)
    assert inc == [("t0", "C1"), ("t1", "C1")]
    assert drop == {
        ("t2", "C1"): "below_min_races",
        ("t4", "C3"): "absent_from_a_half",
        ("t3", "C2"): "only_cell_of_its_code",
    }


def test_too_few_cells_stops():
    laps, races, _ = simulate(1005, noise=0.0, races=4, teams=1)
    with pytest.raises(GateError):
        team.run(laps, races, CFG, samples=2)


def test_halves_are_chronological():
    assert team.split_halves([5, 6, 7, 8, 9]) == ([5, 6], [7, 8, 9])


# --- lineage and L12 -------------------------------------------------------------------------


def test_lineage_table_covers_2023_2024_only_with_a_source():
    table = team.load_lineage()
    assert {s for s, _ in table} == {2023, 2024}
    assert sum(s == 2023 for s, _ in table) == 10 and sum(s == 2024 for s, _ in table) == 10
    assert table[(2023, "AlphaTauri")] == table[(2024, "RB")]
    assert table[(2023, "Alfa Romeo")] == table[(2024, "Kick Sauber")]
    with open(team.LINEAGE_CSV, newline="") as f:
        assert all(r["source"].startswith("https://www.fia.com/") for r in csv.DictReader(f))


def test_unknown_or_missing_team_raises(tmp_path):
    table = team.load_lineage()
    for season, name in ((2023, "RB"), (2025, "Ferrari"), (2023, None)):
        with pytest.raises(LineageError):
            team.lineage_of(table, season, name)
    bad = tmp_path / "lineage.csv"
    rows = team.LINEAGE_CSV.read_text().splitlines()
    bad.write_text("\n".join([*rows, rows[1]]) + "\n")
    with pytest.raises(LineageError):
        team.load_lineage(bad)


@pytest.mark.data
@needs_db
def test_every_database_race_team_name_maps():
    info = AsOf(Access("dev", DB.parent, dev_seasons=DEV))
    t = max(r[0] for r in info.as_of("drivers", _far()).project("available_at").fetchall())
    teams = team.race_teams(info, t + timedelta(seconds=1), team.load_lineage())
    assert len(set(teams.values())) == 10 and len(teams) > 0


def _far():
    from datetime import UTC, datetime

    return datetime(2100, 1, 1, tzinfo=UTC)


@pytest.mark.data
@needs_db
def test_l12_teams_use_only_records_before_the_cutoff(tmp_path):
    """Rewriting every drivers record known from ``t`` on leaves the teams as of ``t``
    unchanged; at a later cutoff the rewritten names are seen and refused (effective)."""
    info = AsOf(Access("dev", DB.parent, dev_seasons=DEV))
    t = info.race_start(9189)  # Las Vegas 2023
    before = team.race_teams(info, t, team.load_lineage())
    copy = tmp_path / "dev.duckdb"
    shutil.copyfile(DB, copy)
    con = duckdb.connect(str(copy))
    con.execute(  # stg_drivers is a view: rewrite its source rows
        "UPDATE raw_drivers SET team_name = 'Scrambled' WHERE session_key IN "
        "(SELECT session_key FROM stg_sessions WHERE date_start >= ?)",
        [t],
    )
    con.close()
    info2 = AsOf(Access("dev", tmp_path, dev_seasons=DEV))
    assert team.race_teams(info2, t, team.load_lineage()) == before
    with pytest.raises(LineageError):
        team.race_teams(info2, t + timedelta(days=30), team.load_lineage())
