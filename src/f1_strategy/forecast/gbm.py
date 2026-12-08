"""GBM rung (docs/modelling_plan.md, D8, D31, D32 and the D31 implementation notes).

LightGBM on race-cross-fitted out-of-fold B2 residuals; forecast = B2 forecast + predicted
residual.

- **Window:** the race's B2 history (D16) on the C-codes supported in it, races in race
  order (``race_order``: race start on real data; synthetic race ids are already in order).
- **Targets:** 5 contiguous race folds; per fold B2 refitted on the other folds (support
  recomputed), ``mu_ir`` = Huber location of the driver's partial residuals over the fold's
  laps of that race; laps without a fitted value in their fold's fit (and every lap of a
  rank-deficient fold) are dropped and counted.
- **Fit:** the last floor(0.2 n) races are the early-stopping set; Huber objective with
  alpha = 1.345 x the MAD-based SD of the fitting targets; the best iteration is used.
  Fewer than ``min_training_rows`` fitting rows or ``min_early_stopping_races`` early-stopping
  races: the window equals B2 (reason recorded).
- **Features:** exactly D32 (``BASE_FEATURES``), then the columns of an admitted group
  (``Features``). Missing values stay missing.
- **Fallback rows:** C-code unsupported in the window, or tyre age above A_max(c): the B2
  forecast bit for bit.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

import lightgbm as lgb
import numpy as np

from f1_strategy import config
from f1_strategy.forecast import b2, support
from f1_strategy.forecast.b2 import B2, B2Config, B2Fit
from f1_strategy.forecast.harness import History
from f1_strategy.simulation.support import a_max

BASE_FEATURES = ("c_code_index", "tyre_age", "race_lap")  # D32
# The [gbm] choices this module implements; any other value in the config is refused.
_IMPLEMENTED = {"target": "cross_fitted_b2_residual", "fold_scheme": "contiguous_races",
                "objective": "huber"}  # fmt: skip


@dataclass(frozen=True)
class GBMConfig:
    num_leaves: int
    min_data_in_leaf: int
    learning_rate: float
    max_trees: int
    early_stopping_rounds: int
    validation_race_share: float
    cv_folds: int
    huber_alpha_scale: float
    seed: int
    deterministic: bool
    num_threads: int
    min_training_rows: int
    min_early_stopping_races: int
    b2: B2Config

    @classmethod
    def from_config(cls) -> GBMConfig:
        g = dict(config.load("model")["gbm"])
        for key, value in _IMPLEMENTED.items():
            if g.pop(key) != value:
                raise ValueError(f"[gbm] {key} must be {value!r}")
        return cls(**g, b2=B2Config.from_config())

    def params(self, alpha: float) -> dict[str, Any]:
        return {
            "objective": "huber", "alpha": alpha, "metric": "huber",
            "num_leaves": self.num_leaves, "min_data_in_leaf": self.min_data_in_leaf,
            "learning_rate": self.learning_rate, "seed": self.seed,
            "deterministic": self.deterministic, "num_threads": self.num_threads,
            "force_col_wise": True, "verbosity": -1,
        }  # fmt: skip


class Features(Protocol):
    """Columns of admitted feature groups: per history lap (training rows) and per grid row."""

    names: tuple[str, ...]

    def training(self, laps: Mapping[str, np.ndarray]) -> np.ndarray: ...

    def forecast(self, grid: Mapping[str, np.ndarray]) -> np.ndarray: ...


@dataclass(frozen=True)
class GBMFit:
    b2: B2Fit | None
    booster: lgb.Booster | None
    a_max: dict[str, int]
    features: tuple[str, ...]
    fallback: str | None  # why the window equals B2 (None: the GBM is used)
    races: tuple = ()  # window races in race order
    fitting_races: tuple = ()
    early_stopping_races: tuple = ()
    fold_races: tuple = ()  # per fold, its races
    rows: int = 0  # cross-fitted target rows
    fitting_rows: int = 0
    dropped_unsupported: int = 0
    dropped_failed_fold: int = 0
    alpha: float | None = None
    best_iteration: int | None = None


def code_index(codes: np.ndarray) -> np.ndarray:
    return np.array([int(str(c).removeprefix("C")) for c in codes], dtype=float)


def base_matrix(compound: np.ndarray, age: np.ndarray, lap: np.ndarray) -> np.ndarray:
    return np.column_stack([code_index(compound), np.asarray(age, dtype=float),
                            np.asarray(lap, dtype=float)])  # fmt: skip


def folds(races: Sequence, k: int) -> list[list]:
    """Contiguous race folds in the given order (empty folds dropped)."""
    return [list(f) for f in np.array_split(np.array(races, dtype=object), k) if len(f)]


def _subset(history: History, mask: np.ndarray) -> History:
    return replace(history, laps={c: v[mask] for c, v in history.laps.items()})


def _cat(parts: list[np.ndarray], dtype) -> np.ndarray:
    return np.concatenate(parts) if parts else np.array([], dtype=dtype)


def cross_fit(history: History, races: Sequence, cfg: GBMConfig) -> dict[str, Any]:
    """Out-of-fold B2 residuals of every lap of ``history`` (D31). Returns the row indices
    into the history, their targets, the fold races and the dropped-lap counts."""
    h = history.laps
    sk = h["session_key"]
    model = B2(cfg.b2)
    ref, k = cfg.b2.reference_age, cfg.b2.huber_k
    rows, targets = [], []
    dropped = {"unsupported": 0, "failed_fold": 0}
    parts = folds(races, cfg.cv_folds)
    for part in parts:
        held = np.isin(sk, part)
        fit = model.fit(_subset(history, ~held))
        idx = np.flatnonzero(held)
        if fit is None:
            dropped["failed_fold"] += idx.size
            continue
        fitted = {c for c in fit.d if c in fit.supported}
        ok = np.isin(h["compound_code"][idx].astype(str), list(fitted))
        dropped["unsupported"] += int((~ok).sum())
        idx = idx[ok]
        partial = h["lap_duration"][idx].astype(float) - b2._pace(
            fit, h["compound_code"][idx].astype(str), h["tyre_age"][idx].astype(int),
            h["lap_number"][idx].astype(int), ref,
        )  # fmt: skip
        group = np.array([f"{s}:{d}" for s, d in zip(sk[idx], h["driver_number"][idx],
                                                      strict=True)])  # fmt: skip
        _, inv = np.unique(group, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        target = np.empty(idx.size)
        for m in np.split(order, np.flatnonzero(np.diff(inv[order])) + 1):
            target[m] = partial[m] - b2.huber_location(partial[m], fit.scale, k)
        rows.append(idx)
        targets.append(target)
    return {"rows": _cat(rows, int), "target": _cat(targets, float),
            "folds": tuple(tuple(p) for p in parts), **dropped}  # fmt: skip


class GBM:
    """Walk-forward GBM: per race, B2 on the history, the cross-fitted targets and one
    LightGBM model; forecasts on the harness grid."""

    uses_history = True

    def __init__(
        self,
        cfg: GBMConfig | None = None,
        nominations: Mapping[int, Mapping[str, str]] | None = None,
        features: Features | None = None,
        race_order: Callable[[Sequence], list] | None = None,
        name: str = "GBM",
    ):
        self.cfg = cfg or GBMConfig.from_config()
        self.b2 = B2(self.cfg.b2, nominations)
        self.features = features
        self.race_order = race_order or sorted
        self.name = name

    @property
    def feature_names(self) -> tuple[str, ...]:
        return BASE_FEATURES + (self.features.names if self.features else ())

    def _matrix(self, compound, age, lap, extra: np.ndarray | None) -> np.ndarray:
        x = base_matrix(compound, age, lap)
        return x if extra is None else np.column_stack([x, extra])

    def fit(self, history: History | None) -> GBMFit:
        cfg = self.cfg
        names = self.feature_names
        fit_b2 = self.b2.fit(history)
        if fit_b2 is None:
            return GBMFit(None, None, {}, names, "no_b2_fit")
        window, ok = support.supported_history(history, cfg.b2.reference_age, cfg.b2.support)
        prof = support.history_profile(window, cfg.b2.reference_age)
        amax = {c: a for c in sorted(ok) if (a := a_max(prof, c, cfg.b2.support)) is not None}
        races = tuple(self.race_order(list(dict.fromkeys(window.laps["session_key"].tolist()))))
        cf = cross_fit(window, races, cfg)
        n_es = math.floor(cfg.validation_race_share * len(races) + 1e-9)
        es = races[len(races) - n_es :] if n_es else ()
        fitting = races[: len(races) - n_es]
        h = window.laps
        rows, y = cf["rows"], cf["target"]
        in_es = np.isin(h["session_key"][rows], es) if es else np.zeros(rows.size, dtype=bool)
        es_with_rows = tuple(r for r in es if np.any(h["session_key"][rows] == r))
        common = {
            "races": races, "fitting_races": fitting, "early_stopping_races": es,
            "fold_races": cf["folds"], "rows": int(rows.size),
            "fitting_rows": int((~in_es).sum()), "dropped_unsupported": cf["unsupported"],
            "dropped_failed_fold": cf["failed_fold"],
        }  # fmt: skip
        if (~in_es).sum() < cfg.min_training_rows:
            return GBMFit(fit_b2, None, amax, names, "min_training_rows", **common)
        if len(es_with_rows) < cfg.min_early_stopping_races:
            return GBMFit(fit_b2, None, amax, names, "min_early_stopping_races", **common)
        extra = self.features.training(h) if self.features else None
        x = self._matrix(h["compound_code"], h["tyre_age"], h["lap_number"], extra)[rows]
        alpha = cfg.huber_alpha_scale * b2.robust_sd(y[~in_es])
        train = lgb.Dataset(x[~in_es], y[~in_es], feature_name=list(names), free_raw_data=False)
        valid = lgb.Dataset(x[in_es], y[in_es], reference=train, free_raw_data=False)
        booster = lgb.train(
            cfg.params(alpha), train, num_boost_round=cfg.max_trees, valid_sets=[valid],
            callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, first_metric_only=True,
                                          verbose=False)],
        )  # fmt: skip
        return GBMFit(fit_b2, booster, amax, names, None, alpha=float(alpha),
                      best_iteration=int(booster.best_iteration), **common)  # fmt: skip

    def active(
        self, fitted: GBMFit, grid: Mapping[str, np.ndarray], base: np.ndarray
    ) -> np.ndarray:
        """Rows that get a GBM correction: a finite B2 forecast on a C-code supported in the
        window at a tyre age up to its A_max."""
        if fitted.booster is None:
            return np.zeros(base.size, dtype=bool)
        age = grid["tyre_age"].astype(int)
        lim = np.array([fitted.a_max.get(str(c), -1) for c in grid["compound_code"]])
        return np.isfinite(base) & (age <= lim)

    def predict(self, fitted: GBMFit, grid: Mapping[str, np.ndarray]) -> np.ndarray:
        base = self.b2.predict(fitted.b2, grid)
        on = self.active(fitted, grid, base)
        if not on.any():
            return base
        extra = self.features.forecast(grid) if self.features else None
        x = self._matrix(grid["compound_code"], grid["tyre_age"], grid["lap_number"], extra)
        out = base.copy()
        out[on] = base[on] + fitted.booster.predict(x[on], num_iteration=fitted.best_iteration)
        return out
