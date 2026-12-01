"""Data support per training window and the prior for unsupported compounds.

Support (docs/evaluation.md, Data support) is counted on the race's training history
(``harness.history``): distinct stints and distinct races per C-code and tyre age. A
compound is *unsupported* in that window when ``A_max`` is None (its reference-age cell
lacks shape support). The flag is per origin and from support alone, so it is the same for
every rung.

Prior (docs/modelling_plan.md, Prior for unsupported compounds; history branch): for an
unsupported C-code ``c`` with relative label ``L`` at the current event, take the training
races whose nomination includes a C-code adjacent to ``c``; at each, the C-code nominated as
``L`` if it is supported and is not ``c``. The prior is the race-weighted mean of that
C-code's values. Inputs are nominations (ungated references) and history only (L9).
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from f1_strategy import config
from f1_strategy.forecast.harness import History
from f1_strategy.forecast.information import AsOf
from f1_strategy.simulation.support import SupportProfile, SupportThresholds, a_max

MAX_AGE = 80


def thresholds() -> SupportThresholds:
    return SupportThresholds.from_config(config.load("model"))


def profile(
    compound: np.ndarray,
    age: np.ndarray,
    stint: Iterable,
    race: Iterable,
    reference_age: int,
    max_age: int = MAX_AGE,
) -> SupportProfile:
    """Distinct stints and races with laps per C-code and tyre age (ages 1..max_age)."""
    stints: dict[tuple, set] = {}
    races: dict[tuple, set] = {}
    for c, a, s, r in zip(compound, age, stint, race, strict=True):
        key = (str(c), int(a))
        stints.setdefault(key, set()).add(s)
        races.setdefault(key, set()).add(r)
    codes = sorted({c for c, _ in stints})
    ages = range(1, max_age + 1)
    return SupportProfile(
        reference_age,
        {c: [len(stints.get((c, a), ())) for a in ages] for c in codes},
        {c: [len(races.get((c, a), ())) for a in ages] for c in codes},
        circuit_races=0,
    )


def history_profile(history: History, reference_age: int) -> SupportProfile:
    h = history.laps
    stint = zip(h["session_key"], h["driver_number"], h["stint_number"], strict=True)
    return profile(h["compound_code"], h["tyre_age"], stint, h["session_key"], reference_age)


def supported_codes(prof: SupportProfile, th: SupportThresholds) -> frozenset[str]:
    return frozenset(c for c in prof.stints if a_max(prof, c, th) is not None)


def supported_history(history: History, reference_age: int, th: SupportThresholds):
    """The history restricted to laps on C-codes supported in it, and those C-codes (D16).
    Unsupported C-codes take the prior, so their laps would only add parameters that no
    forecast uses, and a stray lap on a rare code could make the fit rank-deficient."""
    ok = supported_codes(history_profile(history, reference_age), th)
    h = history.laps
    keep = np.isin(h["compound_code"].astype(str), list(ok))
    return replace(history, laps={c: v[keep] for c, v in h.items()}), ok


def unsupported_origins(
    origins: Mapping[str, np.ndarray],
    history_at: Callable[[Any], History],
    reference_age: int,
    th: SupportThresholds,
) -> np.ndarray:
    """Per origin: its C-code is unsupported in its race's training window."""
    flags = np.zeros(len(origins["session_key"]), dtype=bool)
    for sk in dict.fromkeys(origins["session_key"].tolist()):
        rows = origins["session_key"] == sk
        ok = supported_codes(history_profile(history_at(sk), reference_age), th)
        flags[rows] = [c not in ok for c in origins["compound_code"][rows]]
    return flags


def nominations(info: AsOf) -> dict[int, dict[str, str]]:
    """Race session -> {relative label: C-code} from the ungated reference tables."""
    meeting = dict(
        info.reference("sessions").filter("session_name = 'Race'")
        .project("session_key, meeting_key").fetchall()
    )  # fmt: skip
    by_meeting: dict[int, dict[str, str]] = {}
    rows = info.reference("ref_tyre_nomination").project("meeting_key, compound, compound_code")
    for m, label, code in rows.fetchall():
        by_meeting.setdefault(m, {})[label] = code
    return {sk: by_meeting[m] for sk, m in meeting.items() if m in by_meeting}


def _adjacent(code: str) -> set[str]:
    n = int(code.removeprefix("C"))
    return {f"C{n - 1}", f"C{n + 1}"}


def prior(
    code: str,
    current: Mapping[str, str],
    history_nominations: Iterable[Mapping[str, str]],
    supported: Iterable[str],
    values: Mapping[str, Any],
) -> Any | None:
    """Race-weighted mean of ``values`` over the substitute C-codes (module docstring), or
    None when the code is not nominated at the current event or no training race qualifies."""
    label = {c: lab for lab, c in current.items()}.get(code)
    if label is None:
        return None
    ok, near = set(supported), _adjacent(code)
    picks = [
        values[sub]
        for nom in history_nominations
        if near & set(nom.values())
        and (sub := nom.get(label)) is not None
        and sub != code
        and sub in ok
        and sub in values
    ]
    if not picks:
        return None
    return np.mean(np.asarray(picks, dtype=float), axis=0)
