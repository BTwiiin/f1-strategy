"""T1 origin table: features of each origin as known at ``t0`` (docs/forecasting.md, T1).

Every feature comes from ``AsOf.as_of(..., t0)`` except the fitted set (compound, C-code,
initial tyre age, start lap), which the contract adds at ``t0``. Column meanings:

- ``n_clean_before``: the driver's clean laps in the race known at ``t0`` (deletions in
  force at ``t0``); ``eligible``: at least ``min_clean_laps_before_origin`` of them.
- ``b0``, ``b0_n``: mean of the last 3 such laps (B0, docs/forecasting.md) and their count.
- ``n_mu_laps``, ``mu_fallback``: clean laps at race lap >= ``first_training_race_lap``
  (D2) and whether fewer than ``min_mu_laps`` exist (D16).
- ``laps_remaining_at_start``, ``late_origin``: from the scheduled distance only (D13).
- ``own_laps``: ``(lap_number, compound_code, tyre_age, lap_duration)`` of the same clean
  laps, in lap order, for the driver level of B2 (D16).
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np

from f1_strategy import config
from f1_strategy.forecast.information import AsOf

B0_LAPS = 3
COLUMNS = (
    "season", "session_key", "meeting_key", "circuit_key", "race_index", "driver_number",
    "stint_number", "t0", "lap_start", "compound", "compound_code", "tyre_age_at_start",
    "new_set", "n_clean_before", "eligible", "b0", "b0_n", "n_mu_laps", "mu_fallback",
    "race_laps", "laps_remaining_at_start", "late_origin", "own_laps",
)  # fmt: skip


@dataclass(frozen=True)
class OriginConfig:
    min_clean_laps_before_origin: int
    first_training_race_lap: int
    min_mu_laps: int
    max_stint_lap: int

    @classmethod
    def from_config(cls) -> OriginConfig:
        ev, model = config.load("evaluation"), config.load("model")
        return cls(
            min_clean_laps_before_origin=ev["forecast"]["min_clean_laps_before_origin"],
            first_training_race_lap=model["b2"]["first_training_race_lap"],
            min_mu_laps=model["b2"]["min_mu_laps"],
            max_stint_lap=ev["forecast"]["max_stint_lap"],
        )


class _Schedule:
    """Ungated race schedule: meeting, circuit, season order and scheduled distance."""

    def __init__(self, info: AsOf):
        sessions = info.reference("sessions").filter("session_name = 'Race'")
        if "is_cancelled" in sessions.columns:  # a cancelled race takes no place in the order
            sessions = sessions.filter("NOT coalesce(is_cancelled, false)")
        # Partial caches may lack optional columns (e.g. circuit_key); those read as None.
        cols = ("session_key", "meeting_key", "circuit_key", "year", "date_start")
        present = [c for c in cols if c in sessions.columns]
        races = [
            dict(zip(present, r, strict=True))
            for r in sessions.project(", ".join(present)).fetchall()
        ]
        laps = dict(info.reference("ref_event_rules").project("meeting_key, race_laps").fetchall())
        self.row: dict[int, dict[str, Any]] = {}
        by_year: dict[Any, list[dict]] = {}
        for r in races:
            by_year.setdefault(r.get("year"), []).append(r)
        for group in by_year.values():
            for i, r in enumerate(sorted(group, key=lambda x: x["date_start"])):
                self.row[r["session_key"]] = {
                    "season": r.get("year"),
                    "meeting_key": r["meeting_key"],
                    "circuit_key": r.get("circuit_key"),
                    "race_index": i + 1,
                    "race_laps": laps.get(r["meeting_key"]),
                }


def known_clean_laps(
    info: AsOf, session_key: int, driver_number: int, t: datetime
) -> list[tuple[int, str, int, float]]:
    """``(lap_number, compound_code, tyre_age, lap_duration)`` of the driver's clean laps
    known at ``t``: available before ``t``, with lap deletions and reinstatements in force
    at ``t``."""
    return (
        info.as_of("laps_clean", t, session_key, driver_number)
        .filter("exclusion_reason IS NULL")
        .project("lap_number, compound_code, tyre_age, lap_duration")
        .order("lap_number")
        .fetchall()
    )


def origin_features(
    info: AsOf,
    session_key: int,
    driver_number: int,
    stint_number: int,
    t0: datetime,
    cfg: OriginConfig,
    schedule: _Schedule | None = None,
) -> dict[str, Any]:
    """Features of one origin from information known at ``t0``."""
    fitted = info.fitted_set(session_key, driver_number, stint_number, t0)
    if fitted is None:
        raise ValueError(f"stint {stint_number} of driver {driver_number} unknown at {t0}")
    return features_at(info, session_key, driver_number, fitted, t0, cfg, schedule)


def features_at(
    info: AsOf,
    session_key: int,
    driver_number: int,
    fitted: dict[str, Any],
    t0: datetime,
    cfg: OriginConfig,
    schedule: _Schedule | None = None,
) -> dict[str, Any]:
    """Features of an origin whose fitted set (``stint_number``, ``lap_start``, ``compound``,
    ``compound_code``, ``tyre_age_at_start``) is given: the real stint's (``origin_features``)
    or a hypothetical one (``stint_tool``). Everything else is read as known at ``t0``."""
    laps = known_clean_laps(info, session_key, driver_number, t0)
    durations = [lap[-1] for lap in laps]
    b0_laps = durations[-B0_LAPS:]
    n_mu = sum(lap[0] >= cfg.first_training_race_lap for lap in laps)
    sched = (schedule or _Schedule(info)).row[session_key]
    race_laps = sched["race_laps"]
    remaining = None if race_laps is None else race_laps - fitted["lap_start"] + 1
    return {
        "session_key": session_key,
        "meeting_key": sched["meeting_key"],
        "circuit_key": sched["circuit_key"],
        "race_index": sched["race_index"],
        "driver_number": driver_number,
        "stint_number": fitted["stint_number"],
        "t0": t0,
        "lap_start": fitted["lap_start"],
        "compound": fitted["compound"],
        "compound_code": fitted["compound_code"],
        "tyre_age_at_start": fitted["tyre_age_at_start"],
        "new_set": fitted["tyre_age_at_start"] == 0,
        "n_clean_before": len(laps),
        "eligible": len(laps) >= cfg.min_clean_laps_before_origin,
        "b0": float(np.mean(b0_laps)) if b0_laps else None,
        "b0_n": len(b0_laps),
        "n_mu_laps": n_mu,
        "mu_fallback": n_mu < cfg.min_mu_laps,
        "race_laps": race_laps,
        "laps_remaining_at_start": remaining,
        "late_origin": remaining is not None and remaining <= cfg.max_stint_lap,
        "own_laps": tuple(laps),
    }


def target_laps(lap_start: int, tyre_age_at_start: int, max_stint_lap: int):
    """Race lap and tyre age of stint laps ``1..max_stint_lap`` (stint lap 1 = out-lap),
    from the start lap and initial age only."""
    j = np.arange(1, max_stint_lap + 1)
    return lap_start + j - 1, tyre_age_at_start + j


def origin_table(
    info: AsOf, frame: dict[str, np.ndarray], cfg: OriginConfig | None = None
) -> dict[str, np.ndarray]:
    """Origin features for every row of a scoring frame (``scoring.origin_frame``)."""
    cfg = cfg or OriginConfig.from_config()
    schedule = _Schedule(info)
    rows = [
        {"season": season, **origin_features(info, int(sk), int(d), int(k), t0, cfg, schedule)}
        for season, sk, d, k, t0 in zip(
            frame["season"], frame["session_key"], frame["driver_number"],
            frame["stint_number"], frame["t0"], strict=True,
        )
    ]  # fmt: skip
    return {c: object_column([r[c] for r in rows]) for c in COLUMNS}


def object_column(values: list) -> np.ndarray:
    """1-D object array; tuples stay elements (``np.array`` would add dimensions)."""
    out = np.empty(len(values), dtype=object)
    for i, v in enumerate(values):
        out[i] = v
    return out
