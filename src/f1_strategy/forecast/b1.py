"""Baseline B1 (docs/forecasting.md, Model ladder; D15): B0 plus a global C-code x tyre-age
lookup table.

The table ``m(c, a)`` holds the cell coefficients of a two-way fixed-effects least-squares
fit, ``y = alpha_ir + m(c, a) + e``, with driver-race groups, on the race's training history
(``harness.history``: earlier dry races, race lap >= 6), restricted to C-codes supported in
it, as B2 (D16). Complete pooling (D3); no race-lap term, so the table absorbs the average
common trend and never feeds the strategy layer. The first cell in (C-code, age) order is the
reference (0); forecasts use differences only.

A cell is used when it has at least ``min_stints_per_cell`` stints and
``min_races_per_cell`` races in the window; every other age takes the value of the nearest
used age on the same C-code (ties: the younger age), so ages beyond the oldest used age are
capped at it. A C-code unsupported in the window (``support``) takes the prior for
unsupported compounds instead of its own cells.

Forecast at stint lap ``j``: ``B0 + m(c_new, a0 + j) - mean of m over the B0 laps``, each B0
lap at its own C-code and age (the last ``B0_LAPS`` entries of ``own_laps``).
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from f1_strategy import config
from f1_strategy.forecast import support
from f1_strategy.forecast.harness import History
from f1_strategy.forecast.origins import B0_LAPS
from f1_strategy.simulation.support import SupportThresholds

MAX_AGE = support.MAX_AGE


@dataclass(frozen=True)
class B1Config:
    reference_age: int
    min_stints_per_cell: int
    min_races_per_cell: int
    support: SupportThresholds

    @classmethod
    def from_config(cls) -> B1Config:
        model = config.load("model")
        return cls(
            reference_age=model["tyre"]["reference_age"],
            min_stints_per_cell=model["b1"]["min_stints_per_cell"],
            min_races_per_cell=model["b1"]["min_races_per_cell"],
            support=SupportThresholds.from_config(model),
        )


@dataclass(frozen=True)
class B1Fit:
    table: dict[str, np.ndarray]  # C-code -> m over ages 1..MAX_AGE after the cell rule
    used: dict[str, tuple[int, ...]]  # C-code -> ages with a used cell
    supported: frozenset[str]
    races: tuple


def fit_cells(
    group: np.ndarray, compound: np.ndarray, age: np.ndarray, y: np.ndarray
) -> dict[tuple[str, int], float] | None:
    """Two-way fixed-effects least squares with one-hot cells and group intercepts, solved
    from the normal equations with the group means absorbed. ``None`` if no laps or the cells
    are not all connected through groups (rank-deficient)."""
    if y.size == 0:
        return None
    cells = sorted({(str(c), int(a)) for c, a in zip(compound, age, strict=True)})
    index = {k: i for i, k in enumerate(cells)}
    ci = np.array([index[(str(c), int(a))] for c, a in zip(compound, age, strict=True)])
    _, gi = np.unique(group, return_inverse=True)
    n_g, n_c = int(gi.max()) + 1, len(cells)
    counts = np.zeros((n_g, n_c))
    np.add.at(counts, (gi, ci), 1.0)
    size = counts.sum(axis=1)
    xtx = np.diag(counts.sum(axis=0)) - counts.T @ (counts / size[:, None])
    xty = np.bincount(ci, y, n_c) - counts.T @ (np.bincount(gi, y, n_g) / size)
    a, b = xtx[1:, 1:], xty[1:]  # the first cell is the reference (0)
    if np.linalg.matrix_rank(a) < n_c - 1:
        return None
    coef = np.concatenate([[0.0], np.linalg.solve(a, b)])
    return dict(zip(cells, coef.tolist(), strict=True))


def nearest_table(values: Mapping[int, float], used: tuple[int, ...]) -> np.ndarray:
    """m over ages 1..MAX_AGE: each age takes the nearest used age (ties: the younger)."""
    used_arr = np.array(sorted(used))
    ages = np.arange(1, MAX_AGE + 1)
    dist = np.abs(ages[:, None] - used_arr[None, :])
    pick = used_arr[np.argmin(dist, axis=1)]  # argmin takes the first, i.e. the younger
    return np.array([values[int(a)] for a in pick])


def race_tables(
    fit: B1Fit, session_key, nominations: Mapping[int, Mapping[str, str]]
) -> dict[str, np.ndarray]:
    """Tables used in one race: supported C-codes' own tables, and the prior for nominated
    C-codes unsupported in the window (absent when no prior exists)."""
    ok = [c for c in fit.table if c in fit.supported]
    tables = {c: fit.table[c] for c in ok}
    current = nominations.get(session_key, {})
    past = [nominations[r] for r in fit.races if r in nominations]
    for code in set(current.values()) - set(ok):
        p = support.prior(code, current, past, ok, tables)
        if p is not None:
            tables[code] = p
    return tables


def _m(tables: Mapping[str, np.ndarray], code: str, age: int) -> float:
    t = tables.get(code)
    return float("nan") if t is None else float(t[min(max(int(age), 1), MAX_AGE) - 1])


class B1:
    name = "B1"
    uses_history = True

    def __init__(
        self,
        cfg: B1Config | None = None,
        nominations: Mapping[int, Mapping[str, str]] | None = None,
    ):
        self.cfg = cfg or B1Config.from_config()
        self.nominations = nominations or {}

    def fit(self, history: History | None) -> B1Fit | None:
        races = tuple(dict.fromkeys(history.laps["session_key"].tolist()))
        history, ok = support.supported_history(history, self.cfg.reference_age, self.cfg.support)
        h = history.laps
        group = np.array(
            [f"{s}:{d}" for s, d in zip(h["session_key"], h["driver_number"], strict=True)]
        )
        cells = fit_cells(
            group, h["compound_code"].astype(str), h["tyre_age"].astype(int),
            h["lap_duration"].astype(float),
        )  # fmt: skip
        if cells is None:
            return None
        prof = support.history_profile(history, self.cfg.reference_age)
        used, table = {}, {}
        for c in sorted(ok):
            ages = tuple(
                a + 1
                for a, (s, r) in enumerate(zip(prof.stints[c], prof.races[c], strict=True))
                if s >= self.cfg.min_stints_per_cell and r >= self.cfg.min_races_per_cell
            )
            if ages:
                used[c] = ages
                table[c] = nearest_table({a: cells[(c, a)] for a in ages}, ages)
        return B1Fit(
            table=table,
            used=used,
            supported=ok,
            races=races,  # all training races, for the prior
        )

    def predict(self, fitted: B1Fit | None, grid: Mapping[str, np.ndarray]) -> np.ndarray:
        out = np.full(len(grid["stint_lap"]), np.nan)
        if fitted is None:
            return out
        for sk in dict.fromkeys(grid["session_key"].tolist()):
            tables = race_tables(fitted, sk, self.nominations)
            for k in np.flatnonzero(grid["session_key"] == sk):
                b0, laps = grid["b0"][k], grid["own_laps"][k][-B0_LAPS:]
                if b0 is None or not laps:
                    continue
                old = np.mean([_m(tables, c, a) for _, c, a, _ in laps])
                out[k] = b0 + _m(tables, grid["compound_code"][k], grid["tyre_age"][k]) - old
        return out
