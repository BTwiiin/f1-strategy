"""2024 strategy comparison (docs/protocol_change.md, "Strategy comparison on 2024"): the B2
parameter set, Δ, break-even and the call on hand-made inputs, the bootstrap relabelling and
dropped samples, the field mode, and L2 on a real race (no strategy result is reported)."""

import numpy as np
import pytest
from scramble import scrambled_copy
from test_dev_data import DB, DB_DIR, DEV, _has_m3

from f1_strategy.data.access import Access
from f1_strategy.forecast import scoring
from f1_strategy.forecast import strategy as st
from f1_strategy.forecast.b2 import B2Fit
from f1_strategy.forecast.harness import History
from f1_strategy.forecast.information import AsOf
from f1_strategy.season_strategy import field_columns, summary
from f1_strategy.simulation.plans import EventRules, Plan
from f1_strategy.simulation.simulator import relative_times

REF = 3
DELTA = {"C1": 0.0, "C2": -0.6}
D = {"C1": 0.03, "C2": 0.08}


def _fit(delta=DELTA, d=D, g=0.05):
    return B2Fit(tuple(delta), dict(delta), dict(d), g, 0.4, 5)


def _rules(laps=10, codes=("C1", "C2")):
    return EventRules(race_laps=laps, compounds=codes, stop_counts=(1, 2),
                      min_distinct_dry_compounds=2)  # fmt: skip


def _params(fits, pit=20.0, laps=10, level="circuit"):
    return st.parameter_set(fits, ["C1", "C2"], REF, laps, pit, level, "test")


def _closed_form(plan, laps, pit, delta=DELTA, d=D):
    """Σ over stints of n δ_c + d_c Σ_{a=1..n} (a − REF), plus the pit losses."""
    starts = (1, *(p + 1 for p in plan.pit_laps))
    ends = (*plan.pit_laps, laps)
    t = 0.0
    for c, s, e in zip(plan.compounds, starts, ends, strict=True):
        n = e - s + 1
        t += n * delta[c] + d[c] * (n * (n + 1) / 2 - REF * n)
    return t + plan.n_stops * pit


# --- parameter set and simulator ------------------------------------------------------------


def test_age_effect_is_linear_and_exactly_zero_at_the_reference_age():
    p = _params([_fit()])
    assert p.compounds == ("C1", "C2") and p.max_age == 10
    for i, c in enumerate(p.compounds):
        assert p.pace_offset[0, i] == DELTA[c]
        np.testing.assert_allclose(p.age_effect[0, i], D[c] * (np.arange(1, 11) - REF))
        assert p.age_effect[0, i, REF - 1] == 0.0
        assert np.allclose(np.diff(p.age_effect[0, i]), D[c])  # linear
    assert p.fallback_level == {"C1": "global", "C2": "global", "pit_loss": "circuit"}
    assert p.scenario == 0.05


def test_simulator_time_equals_the_closed_form():
    plans = [Plan(("C1", "C2"), (4,)), Plan(("C2", "C1", "C2"), (3, 6))]
    t = relative_times(plans, _params([_fit()], pit=21.5), _rules())
    for p, v in zip(plans, t[:, 0], strict=True):
        assert v == pytest.approx(_closed_form(p, 10, 21.5), abs=1e-12)


# --- Δ, break-even and the call ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("delta", "lower", "upper", "level", "call"),
    [
        (1.5, 0.2, 2.5, "circuit", "one stop"),
        (-1.5, -2.5, -0.2, "circuit", "two stops"),
        (1.5, -0.1, 2.5, "circuit", "too close"),  # interval reaches 0
        (-1.5, -2.5, 0.1, "circuit", "too close"),
        (0.5, 0.2, 0.9, "circuit", "too close"),  # within the circuit margin 0.78
        (2.0, 1.0, 3.0, "global", "too close"),  # within the global margin 3.16
        (2.0, 1.0, 3.0, "circuit", "one stop"),
        (-3.5, -4.0, -3.0, "global", "two stops"),
        (1.5, np.nan, np.nan, "circuit", "too close"),  # no sample left
    ],
)  # fmt: skip
def test_call(delta, lower, upper, level, call):
    assert st.decide(delta, lower, upper, level) == call


def test_compare_delta_break_even_and_best_plans_by_hand():
    rules = _rules()
    plans = [Plan(("C1", "C2"), (4,)), Plan(("C2", "C1"), (5,)),
             Plan(("C2", "C1", "C2"), (3, 6)), Plan(("C1", "C2", "C2"), (2, 7))]  # fmt: skip
    pit = 3.0
    out = st.compare(plans, _params([_fit()], pit=pit), None, rules, "circuit")
    t = [_closed_form(p, 10, pit) for p in plans]
    i1, i2 = int(np.argmin(t[:2])), 2 + int(np.argmin(t[2:]))
    assert out["best_one_stop"] == plans[i1].id and out["best_two_stop"] == plans[i2].id
    assert out["delta"] == pytest.approx(t[i2] - t[i1], abs=1e-12)
    assert out["break_even"] == pytest.approx(pit - out["delta"])
    # Δ is linear in the pit loss with slope 1, so at the break-even pit loss Δ = 0.
    at = st.compare(plans, _params([_fit()], pit=out["break_even"]), None, rules, "circuit")
    assert at["delta"] == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(out["delta_lower"]) and out["call"] == "too close"


def test_compare_interval_takes_the_best_plan_of_each_class_per_sample():
    rules = _rules()
    plans = [Plan(("C1", "C2"), (4,)), Plan(("C2", "C1"), (5,)),
             Plan(("C2", "C1", "C2"), (3, 6))]  # fmt: skip
    fits = [_fit(d={"C1": 0.03 + 0.01 * k, "C2": 0.08 - 0.01 * k}) for k in range(21)]
    out = st.compare(plans, _params([_fit()]), _params(fits), rules, "circuit")
    d = []
    for k in range(21):
        dk = {"C1": 0.03 + 0.01 * k, "C2": 0.08 - 0.01 * k}
        t = [_closed_form(p, 10, 20.0, d=dk) for p in plans]
        d.append(t[2] - min(t[:2]))
    lo, hi = np.percentile(d, [5, 95])
    assert out["delta_lower"] == pytest.approx(lo) and out["delta_upper"] == pytest.approx(hi)


def test_empty_stop_class_is_no_comparison():
    plans = [Plan(("C1", "C2"), (4,)), Plan(("C2", "C1"), (5,))]
    out = st.compare(plans, _params([_fit()]), None, _rules(), "circuit")
    assert out == {"call": st.NO_COMPARISON}


def test_candidate_plans_exclude_unvalued_codes_and_ages_beyond_history():
    rules = _rules(laps=10, codes=("C1", "C2", "C3"))
    every, n_all = st.candidate_plans(rules, {"C1", "C2", "C3"}, {"C1": 9, "C2": 9, "C3": 9})
    assert n_all == 0
    kept, excluded = st.candidate_plans(rules, {"C1", "C2"}, {"C1": 6, "C2": 9, "C3": 9})
    assert excluded == len(every) - len(kept) > 0
    for p in kept:
        assert "C3" not in p.compounds
        assert all(s.last_age <= {"C1": 6, "C2": 9}[s.compound] for s in p.stints(10))
    assert {p.id for p in kept} == {
        p.id for p in every if "C3" not in p.compounds
        and all(s.last_age <= {"C1": 6, "C2": 9}[s.compound] for s in p.stints(10))
    }  # fmt: skip
    # A C-code without history laps has no largest age: all its plans are excluded.
    kept, _ = st.candidate_plans(rules, {"C1", "C2", "C3"}, {"C1": 9, "C2": 9})
    assert all("C3" not in p.compounds for p in kept)


# --- bootstrap --------------------------------------------------------------------------------


def _history():
    sk = np.array([10, 10, 10, 20, 20], dtype=object)
    laps = {"session_key": sk, "driver_number": np.array([1, 1, 2, 1, 1], dtype=object),
            "tyre_age": np.array([1, 2, 1, 1, 2], dtype=object),
            "compound_code": np.array(["C1", "C1", "C2", "C1", "C2"], dtype=object)}  # fmt: skip
    return History(None, laps)


def test_a_race_drawn_twice_becomes_two_races():
    sample, origin = st.resample(_history(), [10, 20], [0, 0, 1])
    sk = sample.laps["session_key"]
    assert origin == {-1: 10, -2: 10, -3: 20}
    assert [int((sk == k).sum()) for k in (-1, -2, -3)] == [3, 3, 2]
    groups = {f"{s}:{d}" for s, d in zip(sk, sample.laps["driver_number"], strict=True)}
    assert groups == {"-1:1", "-1:2", "-2:1", "-2:2", "-3:1"}  # race 10 gives two groups each
    np.testing.assert_array_equal(sample.laps["tyre_age"][:3], sample.laps["tyre_age"][3:6])


def test_draws_are_reproducible_and_with_replacement():
    a, b = st.draws(5, 200, 0), st.draws(5, 200, 0)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (200, 5) and any(len(set(r)) < 5 for r in a)


def test_dropped_samples_are_counted():
    full = _fit()
    missing = _fit(delta={"C1": 0.0}, d={"C1": 0.03})
    good, dropped = st.usable([full, None, missing, full], ["C1", "C2"])
    assert good == [full, full] and dropped == 2
    assert st.usable([missing], ["C1"]) == ([missing], 0)


# --- field check ------------------------------------------------------------------------------


def test_field_mode():
    assert scoring.field_mode([1, 1, 2, 1, 2]) == (1, ())
    assert scoring.field_mode([1, 2, 2, 1, 3]) == (None, (1, 2))
    assert scoring.field_mode([]) == (None, ())


def test_field_summary_checks_only_eligible_races():
    rows = [
        {"session_key": 1, "dry": True, "checked": True, "driver_number": 1, "stops": 1},
        {"session_key": 1, "dry": True, "checked": True, "driver_number": 2, "stops": 1},
        {"session_key": 1, "dry": True, "checked": True, "driver_number": 3, "stops": 2},
        {"session_key": 2, "dry": True, "checked": False, "driver_number": 1, "stops": 2},
        {"session_key": 3, "dry": False, "checked": False, "driver_number": None, "stops": 0},
        {"session_key": 4, "dry": True, "checked": True, "driver_number": 1, "stops": 1},
        {"session_key": 4, "dry": True, "checked": True, "driver_number": 2, "stops": 2},
    ]
    out = scoring.field_summary(rows)
    assert out[1] == {"dry": True, "checked": True, "mode": 1, "tie": ()}
    assert out[2] == {"dry": True, "checked": False, "mode": None, "tie": ()}
    assert out[3]["dry"] is False and out[3]["mode"] is None
    assert out[4] == {"dry": True, "checked": True, "mode": None, "tie": (1, 2)}


def test_agreement_only_for_a_clear_call_and_a_clear_mode():
    clear = {"checked": True, "mode": 1, "tie": ()}
    assert field_columns({"call": "one stop"}, clear) == {"field_mode": "1", "agreement": "yes"}
    assert field_columns({"call": "two stops"}, clear)["agreement"] == "no"
    assert field_columns({"call": "too close"}, clear)["agreement"] == ""
    tie = {"checked": True, "mode": None, "tie": (1, 2)}
    assert field_columns({"call": "one stop"}, tie) == {"field_mode": "tie 1/2", "agreement": ""}
    off = {"checked": False, "mode": None, "tie": ()}
    assert field_columns({"call": "one stop"}, off) == {"field_mode": "not checked",
                                                        "agreement": ""}  # fmt: skip
    calls = ("one stop", "two stops", "too close", st.NO_COMPARISON)
    rows = [{"call": c, "agreement": a} for c, a in zip(calls, ("yes", "no", "", ""), strict=True)]
    s = summary(rows)
    assert s["calls"] == {"one stop": 1, "two stops": 1, "too close": 1, st.NO_COMPARISON: 1}
    assert s["agreement_races"] == 2 and s["agreement_share"] == 0.5


# --- real data: L2 and the field check executes -----------------------------------------------

RACE, NEXT = 9590, 9598  # Monza and Baku 2024, consecutive dry races
FORECAST_SIDE = ("race", "laps", "compounds", "pit_loss", "pit_loss_level", "best_one_stop",
                 "best_two_stop", "delta", "delta_lower", "delta_upper", "break_even", "call",
                 "excluded_plans", "dropped_samples")  # fmt: skip
needs_db = pytest.mark.skipif(not _has_m3(), reason="development database with M3 tables not built")


def _row(db_dir, sk):
    """The race's forecast-side row, or the error that stops it."""
    cfg = st.StrategyConfig.from_config()
    acc = Access("dev", db_dir, dev_seasons=DEV)
    try:
        return st.race_row(AsOf(acc), sk, cfg, n_boot=3)
    except ValueError as e:
        return e
    finally:
        acc.close()


def _same(a, b):
    """Every forecast-side column equal (NaN equals NaN)."""
    return all(a[c] == b[c] or (a[c] != a[c] and b[c] != b[c]) for c in FORECAST_SIDE)


@pytest.mark.data
@pytest.mark.slow
@needs_db
def test_l2_strategy_row_ignores_records_from_the_race_start_on(tmp_path):
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        t = AsOf(acc).race_start(RACE)
    finally:
        acc.close()
    scrambled = scrambled_copy(DB, tmp_path / "scrambled", t).parent
    base, other = _row(DB_DIR, RACE), _row(scrambled, RACE)
    assert base["call"] != st.NO_COMPARISON  # the row carries a comparison
    assert base["dropped_samples"] < 3  # and an interval
    assert _same(base, other)
    # The scramble reaches the next race: its row changes, or it has no inputs left (every
    # earlier race lap is deleted after the cut, so no pit-loss history remains).
    nxt, nxt_other = _row(DB_DIR, NEXT), _row(scrambled, NEXT)
    assert isinstance(nxt, dict)
    assert isinstance(nxt_other, ValueError) or not _same(nxt, nxt_other)


@pytest.mark.data
@needs_db
def test_field_check_executes_on_2024():
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        field = scoring.field_stops(acc, 2024, 0.80)
    finally:
        acc.close()
    assert len(field) == 24 and sum(f["dry"] for f in field.values()) == 21
    assert all(not f["checked"] for f in field.values() if not f["dry"])
