"""Baselines of the model ladder (docs/forecasting.md, Model ladder)."""

from collections.abc import Mapping

import numpy as np

from f1_strategy.forecast.harness import History


class B0:
    """Persistence: the mean of the driver's last 3 clean laps known at t0, for every stint
    lap of the new stint."""

    name = "B0"
    uses_history = False

    def fit(self, history: History | None) -> None:
        return None

    def predict(self, fitted: None, grid: Mapping[str, np.ndarray]) -> np.ndarray:
        return np.array([np.nan if b is None else b for b in grid["b0"]], dtype=float)
