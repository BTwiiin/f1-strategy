"""2024 strategy comparison, forecast side (docs/protocol_change.md, "Strategy comparison on
2024"). Everything here is known before the race start and read through ``AsOf``; the field
check (after-race data) lives on the scoring side.

- ``parameter_set``: B2 values of one race (``b2.race_parameters``) as a ``ParameterSet``, one
  sample per fit: pace offset delta_c, per-lap age effect d_c (a - reference_age).
- ``candidate_plans``: the legal 1- and 2-stop plans, without plans on a C-code with no B2 value
  or reaching a tyre age above that C-code's largest age in the race's history.
- ``resample``: a race-cluster bootstrap sample of the history, repeated races relabelled.
- ``compare`` and ``decide``: Δ (best two-stop minus best one-stop), its interval, the
  break-even pit loss and the call.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from f1_strategy import config
from f1_strategy.forecast import harness
from f1_strategy.forecast.b2 import B2, B2Config, B2Fit, race_parameters
from f1_strategy.forecast.harness import History
from f1_strategy.forecast.information import AsOf
from f1_strategy.forecast.pit_loss import PitLossReader
from f1_strategy.forecast.support import nominations
from f1_strategy.parameters import ParameterSet
from f1_strategy.simulation.plans import EventRules, Plan, enumerate_plans, load_event_rules
from f1_strategy.simulation.simulator import relative_times

# Pit-loss margin by estimate level: the S10 mean absolute error (reports/m5_baselines.md).
MARGIN = {"circuit": 0.78, "global": 3.16}
INTERVAL = (5.0, 95.0)  # percentiles of Δ over bootstrap samples
NO_COMPARISON = "no comparison"


@dataclass(frozen=True)
class StrategyConfig:
    bootstrap_samples: int
    bootstrap_seed: int
    first_training_race_lap: int
    b2: B2Config

    @classmethod
    def from_config(cls) -> StrategyConfig:
        ev = config.load("evaluation")
        return cls(
            bootstrap_samples=ev["intervals"]["parameter_bootstrap_samples"],
            bootstrap_seed=ev["metrics"]["bootstrap_seed"],
            first_training_race_lap=config.load("model")["b2"]["first_training_race_lap"],
            b2=B2Config.from_config(),
        )


def parameter_set(
    fits: Sequence[B2Fit],
    codes: Sequence[str],
    reference_age: int,
    max_age: int,
    pit_loss: float,
    level: str,
    provenance: str,
) -> ParameterSet:
    """One sample per fit; every fit must value every C-code in ``codes``. B2's tyre values
    are pooled over circuits, so their fallback level is ``global``."""
    ages = np.arange(1, max_age + 1, dtype=float) - reference_age
    return ParameterSet(
        compounds=tuple(codes),
        reference_age=reference_age,
        pace_offset=np.array([[f.delta[c] for c in codes] for f in fits]),
        age_effect=np.array([[f.d[c] * ages for c in codes] for f in fits]),
        pit_loss=np.full(len(fits), float(pit_loss)),
        sample_ids=np.arange(len(fits)),
        scenario=float(fits[0].g),
        fallback_level={**dict.fromkeys(codes, "global"), "pit_loss": level},
        provenance=provenance,
    )


def max_ages(history: History) -> dict[str, int]:
    """Largest tyre age per C-code in the history (the D16 sample B2 is fitted on)."""
    out: dict[str, int] = {}
    for c, a in zip(history.laps["compound_code"], history.laps["tyre_age"], strict=True):
        out[str(c)] = max(out.get(str(c), 0), int(a))
    return out


def candidate_plans(
    rules: EventRules, valued: set[str], ages: Mapping[str, int]
) -> tuple[list[Plan], int]:
    """Legal plans on new sets that use only valued C-codes within their history ages, and the
    number of legal plans excluded. A C-code without history laps has no largest age."""
    kept, excluded = [], 0
    for p in enumerate_plans(rules):
        ok = all(c in valued and c in ages for c in p.compounds) and all(
            s.last_age <= ages[s.compound] for s in p.stints(rules.race_laps)
        )
        if ok:
            kept.append(p)
        else:
            excluded += 1
    return kept, excluded


def draws(n_races: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n_races) race positions of a race-cluster bootstrap, with replacement."""
    return np.random.default_rng(seed).integers(n_races, size=(n_boot, n_races))


def resample(history: History, races: Sequence, draw: Sequence[int]) -> tuple[History, dict]:
    """The history of the drawn races, each draw relabelled as its own race (negative session
    keys), and the map from new to original session key."""
    sk = history.laps["session_key"]
    parts, origin = [], {}
    for j, i in enumerate(draw):
        mask = sk == races[i]
        new = -(j + 1)
        origin[new] = races[i]
        part = {c: v[mask] for c, v in history.laps.items()}
        part["session_key"] = np.full(int(mask.sum()), new, dtype=object)
        parts.append(part)
    laps = {c: np.concatenate([p[c] for p in parts]) for c in history.laps}
    return replace(history, laps=laps), origin


def bootstrap_fits(
    history: History,
    session_key: int,
    noms: Mapping[int, Mapping[str, str]],
    cfg: StrategyConfig,
    n_boot: int,
) -> list[B2Fit | None]:
    """B2 refitted on each bootstrap sample of the history races, with the race's values
    (``race_parameters``; the prior sees the relabelled races' nominations)."""
    races = list(dict.fromkeys(history.laps["session_key"].tolist()))
    out = []
    for draw in draws(len(races), n_boot, cfg.bootstrap_seed):
        sample, origin = resample(history, races, draw)
        ext = {**noms, **{k: noms[v] for k, v in origin.items() if v in noms}}
        fit = B2(cfg.b2, ext).fit(sample)
        out.append(None if fit is None else race_parameters(fit, session_key, ext))
    return out


def usable(fits: Sequence[B2Fit | None], codes: Sequence[str]) -> tuple[list[B2Fit], int]:
    """Bootstrap fits that value every C-code of the plan set, and the number dropped."""
    good = [f for f in fits if f is not None and all(c in f.d for c in codes)]
    return good, len(fits) - len(good)


def decide(delta: float, lower: float, upper: float, level: str) -> str:
    """The call. Δ > 0 favours one stop. Within a class every plan has the same pit loss, so Δ
    grows one-for-one with it and the estimate lies |Δ| from the break-even pit loss, on the
    one-stop side when Δ > 0. A NaN interval (no bootstrap sample left) is never clear."""
    margin = MARGIN[level]
    if lower > 0 and delta > margin:
        return "one stop"
    if upper < 0 and -delta > margin:
        return "two stops"
    return "too close"


def compare(
    plans: Sequence[Plan],
    point: ParameterSet,
    samples: ParameterSet | None,
    rules: EventRules,
    level: str,
) -> dict:
    """Best plan of each class at the point fit, Δ with its bootstrap interval, the break-even
    pit loss and the call; ``no comparison`` when a class has no plan."""
    stops = np.array([p.n_stops for p in plans])
    one, two = np.flatnonzero(stops == 1), np.flatnonzero(stops == 2)
    if one.size == 0 or two.size == 0:
        return {"call": NO_COMPARISON}
    t = relative_times(plans, point, rules)[:, 0]
    i1, i2 = one[np.argmin(t[one])], two[np.argmin(t[two])]
    delta = float(t[i2] - t[i1])
    lower = upper = np.nan
    if samples is not None and samples.n_samples:
        ts = relative_times(plans, samples, rules)
        d = ts[two].min(axis=0) - ts[one].min(axis=0)
        lower, upper = (float(x) for x in np.percentile(d, INTERVAL))
    pit = float(point.pit_loss[0])
    return {
        "best_one_stop": plans[i1].id,
        "best_two_stop": plans[i2].id,
        "delta": delta,
        "delta_lower": lower,
        "delta_upper": upper,
        "break_even": pit - delta,
        "call": decide(delta, lower, upper, level),
    }


def race_inputs(info: AsOf, session_key: int) -> dict:
    """Scheduled race laps and the event rules' name (``config/events/<name>.toml``), from the
    ungated reference tables."""
    meeting = dict(
        info.reference("sessions").filter("session_name = 'Race'")
        .project("session_key, meeting_key").fetchall()
    )[session_key]  # fmt: skip
    rules = {
        m: (laps, name)
        for m, laps, name in info.reference("ref_event_rules")
        .project("meeting_key, race_laps, event_rules").fetchall()
    }  # fmt: skip
    laps, name = rules[meeting]
    return {"laps": int(laps), "event": name}


def race_row(info: AsOf, session_key: int, cfg: StrategyConfig, n_boot: int | None = None) -> dict:
    """The forecast-side strategy row of one race, from records known before its start."""
    n_boot = cfg.bootstrap_samples if n_boot is None else n_boot
    noms = nominations(info)
    codes = sorted(set(noms[session_key].values()))
    inp = race_inputs(info, session_key)
    rules = load_event_rules(inp["laps"], codes, inp["event"])
    pit = PitLossReader(info).estimate_for(session_key)
    if pit["level"] not in MARGIN:
        raise ValueError(f"race {session_key}: no pit-loss estimate ({pit['level']})")
    history = harness.history(info, info.race_start(session_key), cfg.first_training_race_lap)
    fit = B2(cfg.b2, noms).fit(history)
    if fit is None:
        raise ValueError(f"race {session_key}: no B2 fit")
    fit = race_parameters(fit, session_key, noms)
    valued = {c for c in codes if c in fit.d}
    plans, excluded = candidate_plans(rules, valued, max_ages(history))
    used = sorted({c for p in plans for c in p.compounds})
    row = {
        "race": session_key, "laps": inp["laps"], "compounds": "/".join(codes),
        "pit_loss": pit["value"], "pit_loss_level": pit["level"],
        "best_one_stop": "", "best_two_stop": "", "delta": np.nan, "delta_lower": np.nan,
        "delta_upper": np.nan, "break_even": np.nan, "call": NO_COMPARISON,
        "excluded_plans": excluded, "dropped_samples": 0,
    }  # fmt: skip
    if not used:
        return row
    ref = cfg.b2.reference_age
    point = parameter_set([fit], used, ref, inp["laps"], pit["value"], pit["level"],
                          f"B2 point fit, race {session_key}")  # fmt: skip
    boot = bootstrap_fits(history, session_key, noms, cfg, n_boot)
    good, row["dropped_samples"] = usable(boot, used)
    samples = parameter_set(good, used, ref, inp["laps"], pit["value"], pit["level"],
                            f"B2 bootstrap, race {session_key}") if good else None  # fmt: skip
    row.update(compare(plans, point, samples, rules, pit["level"]))
    return row
