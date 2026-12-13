"""In-stint forecast, forecast side (docs/protocol_change.md, "In-stint forecast").

At the checkpoint ``t_k``, the first time ``k`` clean laps of the current stint are known, the
stint's later laps are forecast by:

- ``naive``: the mean of the last ``naive_laps`` clean in-stint laps known at ``t_k``, flat;
- ``shifted``: B2's forecast from the stint start plus ``w_k`` times the mean B2 residual
  (observed - B2) of the clean in-stint laps known at ``t_k``.

Everything is read through ``AsOf``. The candidate times at which the checkpoint is looked for
(each in-stint lap's availability) are an evaluation schedule supplied by the scoring side;
at each candidate, only records known before it are read.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

import duckdb
import numpy as np

from f1_strategy import config
from f1_strategy.forecast.information import AsOf

AFTER = timedelta(microseconds=1)  # AsOf is strict (available_at < t)


@dataclass(frozen=True)
class InStintConfig:
    k: int
    k_descriptive: tuple[int, ...]
    max_checkpoint_stint_lap: int
    naive_laps: int
    weight_season: int
    weights: dict[int, float]  # w_k, absent until fixed

    @classmethod
    def from_config(cls) -> InStintConfig:
        c = config.load("model")["instint"]
        ks = (c["k"], *c["k_descriptive"])
        return cls(
            k=c["k"],
            k_descriptive=tuple(c["k_descriptive"]),
            max_checkpoint_stint_lap=c["max_checkpoint_stint_lap"],
            naive_laps=c["naive_laps"],
            weight_season=c["weight_season"],
            weights={k: c[f"w{k}"] for k in ks if f"w{k}" in c},
        )


def known_stint_laps(
    info: AsOf, session_key: int, driver: int, stint: int, t: datetime
) -> list[tuple[int, float]]:
    """``(stint_lap, lap_duration)`` of the stint's clean laps known at ``t`` (deletions in
    force at ``t``), in stint-lap order."""
    rel = info.as_of("laps_clean", t, session_key, driver).filter("exclusion_reason IS NULL")
    rel = rel.filter(duckdb.ColumnExpression("stint_number") == duckdb.ConstantExpression(stint))
    return rel.project("stint_lap, lap_duration").order("stint_lap").fetchall()


def checkpoint(
    info: AsOf,
    session_key: int,
    driver: int,
    stint: int,
    candidates: Sequence[datetime],
    k: int,
    max_stint_lap: int,
) -> tuple[datetime, list[tuple[int, float]]] | None:
    """``(t_k, laps)``: the first candidate time (an in-stint lap's availability plus 1 µs) at
    which at least ``k`` clean in-stint laps are known, and those laps; ``None`` if none is
    reached or the last known clean lap is beyond ``max_stint_lap``. At the i-th candidate at
    most i laps are known, so the first ``k - 1`` candidates are skipped."""
    for t in sorted(candidates)[k - 1 :]:
        t = t + AFTER
        laps = known_stint_laps(info, session_key, driver, stint, t)
        if len(laps) >= k:
            return (t, laps) if laps[-1][0] <= max_stint_lap else None
    return None


def naive(laps: Sequence[tuple[int, float]], n: int) -> float:
    return float(np.mean([d for _, d in laps[-n:]]))


def mean_residual(laps: Sequence[tuple[int, float]], b2: Mapping[int, float]) -> float:
    """Mean of observed - B2 over the in-stint laps; B2 by stint lap, from the stint start."""
    return float(np.mean([d - b2[j] for j, d in laps]))
