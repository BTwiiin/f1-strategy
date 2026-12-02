"""Green-flag pit loss (M5, S10; D14 and its implementation note) on constructed and
synthetic data: the reference windows, the circuit and global paths, exactness on the
generator, L10 (the target race's own stops never enter its estimate) and the recovery
check (about a second, so it runs in the default suite)."""

import numpy as np
import pytest

from f1_strategy.forecast.pit_loss import PitLossConfig, estimate, stop_losses
from f1_strategy.synthetic import adapter, pit_loss_recovery
from f1_strategy.synthetic.generator import SyntheticConfig, generate_laps

CFG = PitLossConfig(reference_laps=3, min_reference_laps=2)


def _laps(rows):
    """rows: (lap, stint, duration, clean, pit_lap_ok) of driver 1 in race 1."""
    cols = ("lap_number", "stint_number", "lap_duration", "clean", "pit_lap_ok")
    out = {c: np.array(v, dtype=object) for c, v in zip(cols, zip(*rows, strict=True),
                                                         strict=True)}  # fmt: skip
    out["session_key"] = np.ones(len(rows), dtype=int)
    out["driver_number"] = np.ones(len(rows), dtype=int)
    return out


STOP = {"session_key": np.array([1]), "driver_number": np.array([1]),
        "in_lap": np.array([10]), "out_lap": np.array([11])}  # fmt: skip


def _stint(changes=None):
    """Laps 6-9 and 12-15 at 90 s (clean), in-lap 10 at 100 s, out-lap 11 at 105 s."""
    rows = {n: (n, 1, 90.0, True, True) for n in range(6, 10)}
    rows[10] = (10, 1, 100.0, False, True)
    rows[11] = (11, 2, 105.0, False, True)
    rows |= {n: (n, 2, 90.0, True, True) for n in range(12, 16)}
    for n, row in (changes or {}).items():
        if row is None:
            rows.pop(n)
        else:
            rows[n] = row
    return _laps(list(rows.values()))


def test_loss_is_in_lap_plus_out_lap_over_their_windows():
    laps = _stint({7: (7, 1, 99.0, True, True), 6: (6, 1, 0.0, True, True)})
    # Lap 7 is in the window (in_lap - 3) and counts; lap 6 is outside and never does.
    assert stop_losses(STOP, laps, CFG)[0] == pytest.approx((100 - 93) + (105 - 90))


def test_a_missing_reference_lap_is_never_replaced_from_outside_the_window():
    laps = _stint({8: (8, 1, 90.0, False, True), 9: None})  # only lap 7 left before
    assert np.isnan(stop_losses(STOP, laps, CFG)[0])
    laps = _stint({13: None, 14: (14, 2, 90.0, False, True)})  # only lap 12 after
    assert np.isnan(stop_losses(STOP, laps, CFG)[0])
    two = _stint({9: None})  # laps 7 and 8 suffice
    assert stop_losses(STOP, two, CFG)[0] == pytest.approx(10 + 15)


def test_reference_laps_come_from_the_pit_lap_s_own_stint_and_pit_laps_must_be_ok():
    other_stint = _stint({12: (12, 3, 90.0, True, True), 13: (13, 3, 90.0, True, True)})
    assert np.isnan(stop_losses(STOP, other_stint, CFG)[0])  # only lap 14 in stint 2
    flagged = _stint({11: (11, 2, 105.0, False, False)})  # unknown or double-yellow out-lap
    assert np.isnan(stop_losses(STOP, flagged, CFG)[0])


def test_circuit_median_from_earlier_editions_else_global_flagged():
    circuits = np.array(["A", "A", "B", "B", "B"], dtype=object)
    losses = np.array([20.0, 22.0, 25.0, 27.0, np.nan])
    a = estimate("A", circuits, losses)
    assert (a["value"], a["level"], a["stops_used"]) == (21.0, "circuit", 2)
    assert a["naive"] == pytest.approx(23.5) and a["stops_global"] == 4
    c = estimate("C", circuits, losses)  # no earlier edition: global, flagged by its level
    assert (c["value"], c["level"], c["stops_used"]) == (23.5, "global", 4)
    none = estimate("A", circuits[:0], losses[:0])
    assert none["level"] == "none" and np.isnan(none["value"])


def test_noise_free_generator_losses_equal_the_analytic_value():
    """Check (a) on a small data set: true pit loss plus the tyre and trend terms of the
    reference laps actually used."""
    gen = SyntheticConfig(n_races=4, noise_sd=0.0)
    data = generate_laps(gen)
    stops, laps = adapter.pit_tables(data)
    got = stop_losses(stops, laps, CFG)
    want = pit_loss_recovery.expected_losses(gen, data, stops, laps, CFG)
    assert np.isfinite(got).sum() > 50
    assert np.array_equal(np.isfinite(got), np.isfinite(want))
    assert np.max(np.abs(got - want)[np.isfinite(got)]) < 1e-9


def test_l10_the_target_race_s_own_stops_never_enter_its_estimate():
    """The estimate for race r uses stops of earlier races only: rewriting r's own lap times
    leaves it bit-identical, while the next race's estimate (which pools r) changes."""
    data = generate_laps(SyntheticConfig(n_races=6, noise_sd=0.3))
    stops, laps = adapter.pit_tables(data)
    r = 4

    def est(lp, race):
        loss = stop_losses(stops, lp, CFG)
        before = stops["session_key"] < race
        return estimate(race, stops["session_key"][before], loss[before])

    changed = dict(laps)
    changed["lap_duration"] = np.where(laps["session_key"] == r, laps["lap_duration"] + 30.0,
                                       laps["lap_duration"])  # fmt: skip
    changed["lap_duration"] = np.where(
        (laps["session_key"] == r) & ~laps["clean"].astype(bool),
        changed["lap_duration"] + 5.0, changed["lap_duration"],
    )  # fmt: skip
    assert est(laps, r) == est(changed, r)
    assert est(laps, r + 1)["value"] != est(changed, r + 1)["value"]


def test_pit_loss_recovery_check():
    result = pit_loss_recovery.run()
    assert result["exact"]["passed"], result["exact"]
    assert result["recovery"]["passed"], result["recovery"]
