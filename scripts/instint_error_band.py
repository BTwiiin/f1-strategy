"""Error band of the stint tool's in-stint mode: 5 %, 50 % and 95 % quantiles of the in-stint
forecast's error (B2 + level shift with w₃ from config, forecast - actual) by stint lap on the
2024 in-stint common scored set (k = 3). 2024 only, never 2025.

    uv run python scripts/instint_error_band.py

The set is ``season_instint.origin_rows(2024, 3)`` and the forecasts ``season_instint.scored``,
as in ``reports/instint_2024.md`` (5,594 target laps). Quantiles use numpy's default (linear)
method; a stint lap without target laps (stint laps 1-4: the third clean in-stint lap is at
stint lap 4 at the earliest) has empty quantiles. Writes
``reports/instint_error_quantiles_2024.csv``; the output is deterministic.
"""

import csv

import numpy as np

from f1_strategy import config, runtime, season_instint
from f1_strategy.forecast import instint

SEASON, K, EXPECTED_LAPS = 2024, 3, 5594
OUT = runtime.REPORTS / "instint_error_quantiles_2024.csv"
QUANTILES = (0.05, 0.50, 0.95)


def main() -> None:
    w = instint.InStintConfig.from_config().weights[K]
    s = season_instint.scored(season_instint.origin_rows(SEASON, K), w)
    if s["observed"].size != EXPECTED_LAPS:
        n = s["observed"].size
        raise RuntimeError(f"in-stint set differs from reports/instint_2024.md: {n} laps")
    err = s["shift"] - s["observed"]
    with OUT.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["stint_lap", "n", "q05", "q50", "q95"])
        for j in range(1, config.load("evaluation")["forecast"]["max_stint_lap"] + 1):
            e = err[s["stint_lap"] == j]
            qs = np.quantile(e, QUANTILES) if e.size else [np.nan] * len(QUANTILES)
            out.writerow([j, e.size, *("" if q != q else f"{q:.4f}" for q in qs)])
    print(f"{err.size} target laps; wrote {OUT.name}")


if __name__ == "__main__":
    main()
