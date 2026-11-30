"""Walk-forward harness (M5): history at each race start and forecasts per origin and stint
lap (docs/forecasting.md, T1; D11, D16).

The harness is forecast-side: it reads only through ``AsOf`` and never sees targets. Joining
forecasts to targets and scoring them happens on the scoring side.

- ``history``: the training sample available at a race start: clean laps of earlier dry
  races at race lap >= ``first_training_race_lap`` (D2, D16), with dryness from
  ``race_eligibility`` as known before the race starts. The current race never enters.
- ``forecast_grid``: one row per origin and stint lap 1..``max_stint_lap``, with the
  target lap's race lap and tyre age from the start lap and initial age only, as in
  ``origins.target_laps`` (L5: target lap and tyre age depend only on the stint
  start).
- ``run``: per race in time order, history once (only if a model uses it), then each
  model's forecasts for the race's eligible origins; other rows stay NaN.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

import duckdb
import numpy as np

from f1_strategy.forecast.information import AsOf

HISTORY_COLUMNS = (
    "session_key", "driver_number", "stint_number", "lap_number", "compound_code", "tyre_age",
    "lap_duration", "available_at",
)  # fmt: skip
GRID_FROM_ORIGIN = (
    "season", "session_key", "race_index", "driver_number", "stint_number", "t0", "lap_start",
    "compound_code", "tyre_age_at_start", "new_set", "eligible", "b0", "mu_fallback",
    "late_origin", "own_laps",
)  # fmt: skip


@dataclass(frozen=True)
class History:
    race_start: datetime
    laps: dict[str, np.ndarray]


class Model(Protocol):
    name: str
    uses_history: bool

    def fit(self, history: History | None) -> Any: ...

    def predict(self, fitted: Any, grid: Mapping[str, np.ndarray]) -> np.ndarray: ...


def history(info: AsOf, race_start: datetime, first_training_race_lap: int) -> History:
    """Training sample known at ``race_start`` (D16)."""
    laps = (
        info.as_of("laps_clean", race_start)
        .filter("session_name = 'Race' AND exclusion_reason IS NULL")
        .filter(
            duckdb.ColumnExpression("lap_number")
            >= duckdb.ConstantExpression(first_training_race_lap)
        )
    )
    # Dry races known before the start; two gated relations cannot be joined (both carry $t).
    dry = [
        r[0]
        for r in info.as_of("race_eligibility", race_start)
        .filter("dry")
        .project("session_key")
        .fetchall()
    ]
    if not dry:
        rows = []
    else:
        keys = duckdb.ColumnExpression("session_key").isin(*map(duckdb.ConstantExpression, dry))
        rel = laps.filter(keys).project(", ".join(HISTORY_COLUMNS))
        rows = rel.order("session_key, driver_number, lap_number").fetchall()
    cols = list(zip(*rows, strict=True)) if rows else [()] * len(HISTORY_COLUMNS)
    return History(
        race_start,
        {c: np.array(v, dtype=object) for c, v in zip(HISTORY_COLUMNS, cols, strict=True)},
    )


def forecast_grid(origins: Mapping[str, np.ndarray], max_stint_lap: int) -> dict[str, np.ndarray]:
    """One row per origin and stint lap 1..``max_stint_lap``."""
    n = len(origins["session_key"])
    j = np.tile(np.arange(1, max_stint_lap + 1), n)
    row = np.repeat(np.arange(n), max_stint_lap)
    grid = {c: np.asarray(origins[c], dtype=object)[row] for c in GRID_FROM_ORIGIN}
    grid["origin_row"] = row
    grid["stint_lap"] = j
    grid["lap_number"] = grid["lap_start"].astype(int) + j - 1
    grid["tyre_age"] = grid["tyre_age_at_start"].astype(int) + j
    return grid


def _race_order(grid: Mapping[str, np.ndarray]) -> list:
    first = {}
    for sk, season, idx in zip(
        grid["session_key"], grid["season"], grid["race_index"], strict=True
    ):
        first.setdefault(sk, (season, idx))
    return sorted(first, key=lambda sk: first[sk])


def run(
    origins: Mapping[str, np.ndarray],
    history_at: Callable[[Any], History],
    models: Sequence[Model],
    max_stint_lap: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Forecasts of every model on the grid; NaN outside eligible origins (D11)."""
    grid = forecast_grid(origins, max_stint_lap)
    out = {m.name: np.full(len(grid["stint_lap"]), np.nan) for m in models}
    needs_history = any(m.uses_history for m in models)
    eligible = grid["eligible"].astype(bool)
    for sk in _race_order(grid):
        rows = np.flatnonzero((grid["session_key"] == sk) & eligible)
        if rows.size == 0:
            continue
        hist = history_at(sk) if needs_history else None
        part = {c: v[rows] for c, v in grid.items()}
        for m in models:
            out[m.name][rows] = np.asarray(m.predict(m.fit(hist), part), dtype=float)
    return grid, out


def real_history_at(info: AsOf, first_training_race_lap: int) -> Callable[[int], History]:
    """History of a development race, computed at its start."""
    return lambda sk: history(info, info.race_start(int(sk)), first_training_race_lap)
