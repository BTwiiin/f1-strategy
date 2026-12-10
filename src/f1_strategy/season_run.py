"""Model comparison, strategy comparison and pit-loss error of one season.

    uv run python -m f1_strategy.season_run --season <year> [--out <dir>]

Writes ``model_comparison_<season>``, ``strategy_<season>`` and ``pit_loss_<season>`` (.csv
and .md) to ``--out`` (default ``reports/``). Rules: docs/protocol_change.md. A development
season reads ``dev.duckdb``; a holdout season reads ``holdout.duckdb``, only at the freeze tag
(``runtime.access``). Every part is computed before anything is written.
"""

import argparse
import time
from pathlib import Path

from f1_strategy import runtime, season_comparison, season_pit_loss, season_strategy


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="season_run")
    p.add_argument("--season", type=int, required=True)
    p.add_argument("--out", type=Path, default=runtime.REPORTS)
    args = p.parse_args(argv)
    runtime.role(args.season)  # refuses a season that is neither development nor holdout
    args.out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    comparison = season_comparison.run(args.season)
    print(f"comparison: {time.perf_counter() - t:.0f} s, winner {comparison['winner']}",
          flush=True)  # fmt: skip
    t = time.perf_counter()
    rows, summ = season_strategy.run(args.season)
    strategy_s = time.perf_counter() - t
    print(f"strategy: {strategy_s:.0f} s, {summ}", flush=True)
    t = time.perf_counter()
    pit = season_pit_loss.run(args.season)
    print(f"pit loss: {time.perf_counter() - t:.0f} s, {len(pit['races'])} races scored",
          flush=True)  # fmt: skip
    season_comparison.write(comparison, args.season, args.out)
    season_strategy.write(rows, summ, strategy_s, args.season, args.out)
    season_pit_loss.write(pit, args.season, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
