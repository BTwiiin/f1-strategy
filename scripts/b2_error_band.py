"""Error band of the stint tool: 5 %, 50 % and 95 % quantiles of B2's error (forecast - actual)
by stint lap on the 2024 common scored set.

    uv run python scripts/b2_error_band.py

B2's walk-forward forecasts are built as in ``season_comparison.forecasts`` (B2 only) and scored
on ``season_comparison.scored_set``; the set must be M5's (7,355 target laps). Quantiles use
numpy's default (linear) method; a stint lap without target laps (stint lap 1: the out-lap is
never a clean lap) has empty quantiles. Writes ``reports/b2_error_quantiles_2024.csv``; the
output is deterministic.
"""

import csv

import numpy as np

from f1_strategy import runtime, season_comparison
from f1_strategy.forecast import harness, origins, scoring, support
from f1_strategy.forecast.b2 import B2
from f1_strategy.forecast.information import AsOf

SEASON = 2024
OUT = runtime.REPORTS / "b2_error_quantiles_2024.csv"
QUANTILES = (0.05, 0.50, 0.95)


def main() -> None:
    cfg = origins.OriginConfig.from_config()
    acc_s = runtime.access(SEASON)
    try:
        frame = scoring.origin_frame(acc_s)
    finally:
        acc_s.close()
    keep = frame["season"].astype(int) == SEASON
    frame = {c: v[keep] for c, v in frame.items()}
    acc = runtime.access(SEASON)
    try:
        info = AsOf(acc)
        table = origins.origin_table(info, frame, cfg)
        b2 = B2(nominations=support.nominations(info))
        history_at = harness.real_history_at(info, cfg.first_training_race_lap)
        grid, out = harness.run(table, history_at, [b2], cfg.max_stint_lap)
    finally:
        acc.close()
    s = season_comparison.scored_set(grid, out, [b2.name], SEASON)
    n_set = len(s["observed"])
    if n_set != season_comparison.M5[SEASON][1]:
        raise RuntimeError(f"common scored set differs from M5: {n_set}")
    err = s[b2.name] - s["observed"]
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stint_lap", "n", "q05", "q50", "q95"])
        for j in range(1, cfg.max_stint_lap + 1):
            e = err[s["stint_lap"] == j]
            qs = np.quantile(e, QUANTILES) if e.size else [np.nan] * len(QUANTILES)
            w.writerow([j, e.size, *("" if q != q else f"{q:.4f}" for q in qs)])
    print(f"{n_set} target laps; wrote {OUT.name}")


if __name__ == "__main__":
    main()
