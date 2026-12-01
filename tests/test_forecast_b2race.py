"""B2 + race (M5, S8; D12, D18 and its implementation note) on synthetic data: the generator's
per-race shifts, the combination, tau^2, estimability and informative drivers, equality with
B2 when nothing is updated, and L6 (the current-race update is unchanged by records known
after t0 and by after-the-fact race properties) through the AsOf reader."""

import numpy as np
import pytest
from scramble import scrambled_copy
from test_canonical import DEV, RACE, _build, at, load_references, rich_api

from f1_strategy.data.access import Access
from f1_strategy.forecast import harness, origins, scoring
from f1_strategy.forecast.b2 import B2, B2Config
from f1_strategy.forecast.b2race import (
    RULES,
    B2Race,
    Fit,
    RaceUpdateConfig,
    combine,
    estimable,
    huber_fit,
    informative_drivers,
    quantity,
    real_race_laps,
    tau2_moments,
)
from f1_strategy.forecast.information import AsOf
from f1_strategy.simulation.support import SupportThresholds
from f1_strategy.synthetic import adapter
from f1_strategy.synthetic.generator import SyntheticConfig, generate_laps

SUPPORT = SupportThresholds(
    min_stints_per_age=10, min_races_per_age=3, min_circuit_races=1, extrapolation_margin_laps=3
)
B2_CFG = B2Config(reference_age=6, huber_k=1.345, first_training_race_lap=6, support=SUPPORT)
ORIGIN_CFG = origins.OriginConfig(
    min_clean_laps_before_origin=3, first_training_race_lap=6, min_mu_laps=3, max_stint_lap=15
)
# Test settings: fewer bootstrap draws and races than [race_update], so updates can fire on
# small synthetic windows.
FAST = RaceUpdateConfig(min_drivers=3, min_tau2_races=4, bootstrap_samples=20, bootstrap_seed=0)
SHIFTED = SyntheticConfig(
    n_races=7, n_drivers=12, noise_sd=0.3,
    race_offset_sd=0.2, race_degradation_sd=0.02, race_trend_sd=0.01,
)  # fmt: skip


def test_race_shifts_default_to_zero_and_enter_lap_times_exactly():
    base = SyntheticConfig(n_races=3, n_drivers=6)
    plain = generate_laps(base)
    assert plain.race_shift == {}
    shifted = generate_laps(
        SyntheticConfig(n_races=3, n_drivers=6, race_offset_sd=0.3, race_degradation_sd=0.02,
                        race_trend_sd=0.01)
    )  # fmt: skip
    expected = np.zeros(plain.lap.size)
    for r, (off, deg, trend) in shifted.race_shift.items():
        for i, c in enumerate(base.compounds):
            m = (plain.race_id == r) & (plain.compound == c)
            expected[m] = off[i] + deg[i] * (plain.tyre_age[m] - base.reference_age)
        m = plain.race_id == r
        expected[m] -= trend * (plain.lap[m] - 1)
    assert np.allclose(shifted.lap_time - plain.lap_time, expected, atol=1e-9)


def test_combine_is_the_precision_weighted_mean_with_its_limits():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(3, 3))
    cov = a @ a.T + 0.1 * np.eye(3)
    tau2, th, tr = np.array([0.2, 0.5, 0.05]), rng.normal(size=3), rng.normal(size=3)
    ph, pr = np.diag(1 / tau2), np.linalg.inv(cov)
    precision_form = np.linalg.solve(ph + pr, ph @ th + pr @ tr)
    assert combine(th, tau2, tr, cov) == pytest.approx(precision_form, abs=1e-10)
    assert combine(th, tau2 * 1e12, tr, cov) == pytest.approx(tr, abs=1e-6)
    assert combine(th, tau2 * 1e-12, tr, cov) == pytest.approx(th, abs=1e-6)


def test_tau2_is_variance_minus_mean_sampling_variance_floored_at_zero():
    est = np.array([0.1, 0.3, -0.2, 0.4])
    assert tau2_moments(est, np.full(4, 0.01)) == pytest.approx(np.var(est, ddof=1) - 0.01)
    assert tau2_moments(est, np.full(4, 10.0)) == 0.0


def _laps(rows):
    """rows: (driver, stint, lap, code, age, time)."""
    cols = ("driver_number", "stint_number", "lap_number", "compound_code", "tyre_age",
            "lap_duration")  # fmt: skip
    return {c: np.array(v, dtype=object) for c, v in zip(cols, zip(*rows, strict=True),
                                                           strict=True)}  # fmt: skip


def _fit(laps):
    return huber_fit(laps["driver_number"].astype(int), laps["compound_code"].astype(str),
                     laps["tyre_age"].astype(int), laps["lap_number"].astype(int),
                     laps["lap_duration"].astype(float), 6, 1.345)  # fmt: skip


def test_first_stints_alone_estimate_only_what_the_design_identifies():
    """In first stints tyre age and race lap rise together, so d and g are collinear within
    each driver. The rank-deficient fit uses a reduced full-rank parameterisation: d and g
    are not estimable, d - g is, and on noise-free data it is exact (D18 note, decision 4
    per parameter). A later stint at a different age-lap offset makes the design full rank."""
    d_true, g_true = 0.05, 0.06
    first = [(d, 1, n, "C2", n + 1, 90 + d + d_true * (n + 1 - 6) - g_true * n)
             for d in range(4) for n in range(6, 15)]  # fmt: skip
    fit = _fit(_laps(first))
    assert isinstance(fit, Fit) and not fit.full_rank
    v_d, v_g = quantity(fit.codes, "d", "C2"), quantity(fit.codes, "g")
    assert not estimable(fit, v_d) and not estimable(fit, v_g)
    assert estimable(fit, v_d - v_g)
    assert (v_d - v_g) @ fit.coef == pytest.approx(d_true - g_true, abs=1e-9)
    rng = np.random.default_rng(0)
    second = [(0, 2, n, "C2", n - 14, 89 + rng.normal(0, 0.1)) for n in range(16, 22)]
    full = _fit(_laps(first + second))
    assert isinstance(full, Fit) and full.full_rank
    assert estimable(full, v_d) and estimable(full, v_g)


def test_a_fit_that_does_not_converge_yields_no_estimate(monkeypatch):
    """Safety net (D18 note): a fit still not converged after MAX_ITER is not an estimate."""
    from f1_strategy.forecast import b2race

    rng = np.random.default_rng(0)
    rows = [(d, 1, n, "C2", n + 1, 90 + rng.normal(0, 0.3)) for d in range(4) for n in
            range(6, 15)] + [(0, 2, n, "C2", n - 14, 89.0) for n in range(16, 22)]  # fmt: skip
    monkeypatch.setattr(b2race, "MAX_ITER", 1)
    assert _fit(_laps(rows)) == "not_converged"


def test_informative_drivers_follow_the_d18_note():
    laps = _laps([
        (1, 1, 6, "C2", 6, 90.0), (1, 1, 7, "C2", 7, 90.0), (1, 2, 9, "C3", 1, 90.0),
        (2, 1, 6, "C3", 6, 90.0), (2, 1, 7, "C3", 6, 90.0),  # one tyre age only
        (3, 1, 6, "C2", 6, 90.0),
    ])  # fmt: skip
    assert informative_drivers(laps, "delta", "C3") == 1  # driver 1 runs C3 and another code
    assert informative_drivers(laps, "d", "C2") == 1  # driver 1: two ages on C2
    assert informative_drivers(laps, "d", "C3") == 0
    assert informative_drivers(laps, "g") == 1  # driver 1: two stints


def _run(data, models):
    table = adapter.origin_table(data, ORIGIN_CFG, data.lap.max())
    return harness.run(table, adapter.history_at(data, 6), models, 15)


def test_nothing_updated_gives_b2_bit_for_bit():
    data = generate_laps(SHIFTED)
    blocked = RaceUpdateConfig(3, 10**6, 20, 0)
    race = B2Race(adapter.race_laps(data, 6), blocked, B2_CFG, adapter.nominations(data))
    grid, out = _run(data, [B2(B2_CFG, adapter.nominations(data)), race])
    assert np.isfinite(out["B2"]).any()
    assert np.array_equal(out["B2"], out["B2_race"], equal_nan=True)
    statuses = [s for u in race.updates for s in u["status"].values()]
    assert statuses and "updated" not in statuses


def test_updates_fire_keep_the_scored_rows_and_report_every_blocking_rule():
    """With per-race shifts, tau^2 > 0 and late origins update; B2 + race is finite exactly
    where B2 is (the common scored set is unchanged), and every status is a rule or
    'updated'."""
    data = generate_laps(SHIFTED)
    race = B2Race(adapter.race_laps(data, 6), FAST, B2_CFG, adapter.nominations(data))
    grid, out = _run(data, [B2(B2_CFG, adapter.nominations(data)), race])
    assert np.array_equal(np.isfinite(out["B2"]), np.isfinite(out["B2_race"]))
    statuses = [s for u in race.updates for s in u["status"].values()]
    assert set(statuses) <= {*RULES, "updated"}
    assert "updated" in statuses and "not_estimable" in statuses
    assert {o for (_, o) in race.fit_log} <= {"ok", "rank_deficient", "not_converged"}
    changed = np.isfinite(out["B2"]) & (out["B2"] != out["B2_race"])
    assert changed.any()


# --- L6 on the synthetic race read through AsOf (scrambled copy) --------------------------


@pytest.fixture
def references(tmp_path):
    csv = tmp_path / "events.csv"
    csv.write_text(
        "season,meeting_key,meeting_name,event_rules,race_laps,hard,medium,soft,source\n"
        "2024,1,Test Grand Prix,,20,C1,C2,C3,https://example.test/nomination\n"
    )
    return load_references(csv)


def _forecasts(db_dir, frame, history, cfg):
    acc = Access("dev", db_dir, dev_seasons=DEV)
    try:
        info = AsOf(acc)
        table = origins.origin_table(info, frame, ORIGIN_CFG)
        reader = real_race_laps(info, 6)
        model = B2Race(reader, cfg, B2_CFG)
        grid, out = harness.run(table, lambda sk: history, [model], 15)
        read = {
            (int(k), t): {c: v.tolist() for c, v in reader(RACE, t, 0).items()}
            for k, t in zip(grid["origin_row"], grid["t0"], strict=True)
        }
        return grid, out, read, model.updates
    finally:
        acc.close()


def test_l6_update_ignores_records_known_after_t0(tmp_path, references):
    """Scrambling every record known from driver 1's t0 (540) on, and flipping the race's
    after-the-fact eligibility, leaves the current-race laps read at that t0 and its
    B2 + race forecasts bit-identical; driver 2's later origin (722) reads changed laps, so
    the scramble reaches the reader.

    The reader is the only path from the database into the update, which is a pure function
    of the history fit and the laps it returns; so the reader's identity carries L6 here. This
    race is too small for any quantity to be estimable before the cut (statuses compared
    below), so the forecast identity is the B2 path: the real-data L6 cuts, run with the
    real-data part of S8, must show updates firing."""
    history = adapter.history_at(generate_laps(SHIFTED), 6)(SHIFTED.n_races)
    db = _build(tmp_path, rich_api(), references)
    acc = Access("dev", db, dev_seasons=DEV)
    try:
        frame = scoring.origin_frame(acc)
    finally:
        acc.close()
    cut = at(540)
    scrambled = scrambled_copy(db / "dev.duckdb", tmp_path / "scrambled", cut).parent
    permissive = RaceUpdateConfig(1, 2, 20, 0)
    grid, full, read, updates = _forecasts(db, frame, history, permissive)
    _, other, read2, updates2 = _forecasts(scrambled, frame, history, permissive)
    before = np.array([t <= cut for t in grid["t0"]])
    assert before.any() and (~before).any()
    keys_before = {k for k in read if k[1] <= cut}
    assert all(read[k] == read2[k] for k in keys_before)
    assert any(read[k] != read2[k] for k in read if k[1] > cut)
    assert np.isfinite(full["B2_race"][before]).all()
    assert np.array_equal(full["B2_race"][before], other["B2_race"][before], equal_nan=True)
    status = {(u["driver_number"], u["stint_number"]): u["status"] for u in updates}
    status2 = {(u["driver_number"], u["stint_number"]): u["status"] for u in updates2}
    first = (1, 2)  # driver 1's origin, t0 = 540
    assert status[first] == status2[first]
