"""In-stint forecast, scoring side (docs/protocol_change.md, "In-stint forecast").

- ``origin_rows``: per M5-population origin of a season (eligible origin, dry race, B2 forecast
  from the stint start), the checkpoint ``t_k``, the clean in-stint laps known then, the naive
  level, the mean B2 residual, and the clean targets after ``s_k`` (final classification).
- ``weight``: ``w_k``, fixed once from ``weight_season`` (2023): the OLS slope (with intercept,
  intercept dropped) of the mean B2 residual over the targets on the mean B2 residual of the
  in-stint laps, one point per origin.

    uv run python -m f1_strategy.season_instint --weights
"""

import argparse

import numpy as np

from f1_strategy import config, runtime
from f1_strategy.data import sql as sqlfiles
from f1_strategy.data.access import Access
from f1_strategy.forecast import harness, instint, origins, scoring, support
from f1_strategy.forecast.b2 import B2
from f1_strategy.forecast.information import AsOf

KEY = scoring.KEY


def _access(season: int) -> Access:
    """A burn-in season is not scored by ``runtime.access``; it is read from the development
    database like every other development-database season."""
    if season in config.load("evaluation")["splits"]["burn_in_seasons"]:
        return Access("dev", runtime.DB_DIR, dev_seasons=runtime.dev_seasons())
    return runtime.access(season)


def origin_rows(season: int, k: int) -> list[dict]:
    cfg, icfg = origins.OriginConfig.from_config(), instint.InStintConfig.from_config()
    max_lap = cfg.max_stint_lap
    acc_s = _access(season)
    try:
        frame = scoring.origin_frame(acc_s)
        outcome = scoring.outcomes(acc_s)
        target = scoring.targets(acc_s, max_lap)
        times: dict[tuple, list] = {}
        for sk, d, st, t in acc_s.con.sql(sqlfiles.load("instint_lap_times")).fetchall():
            times.setdefault((sk, d, st), []).append(t)
    finally:
        acc_s.close()
    keep = frame["season"].astype(int) == season
    frame = {c: v[keep] for c, v in frame.items()}
    keys = zip(*(outcome[c] for c in KEY), strict=True)
    dry = {tuple(int(x) for x in key) for key, ok in zip(keys, outcome["dry"], strict=True) if ok}
    tgt: dict[tuple, list[tuple[int, float]]] = {}
    for *key, j, y in zip(*(target[c] for c in KEY), target["stint_lap"], target["lap_duration"],
                          strict=True):  # fmt: skip
        tgt.setdefault(tuple(int(x) for x in key), []).append((int(j), float(y)))
    acc = _access(season)
    rows = []
    try:
        info = AsOf(acc)
        table = origins.origin_table(info, frame, cfg)
        b2 = B2(nominations=support.nominations(info))
        history_at = harness.real_history_at(info, cfg.first_training_race_lap)
        grid, out = harness.run(table, history_at, [b2], max_lap)
        f = out[b2.name]
        for i in np.flatnonzero(table["eligible"].astype(bool)):
            key = tuple(int(table[c][i]) for c in KEY)
            sel = np.flatnonzero(grid["origin_row"] == i)
            fc = {int(grid["stint_lap"][g]): float(f[g]) for g in sel}
            if key not in dry or not all(np.isfinite(list(fc.values()))):
                continue
            cp = instint.checkpoint(info, *key, times.get(key, []), k,
                                    icfg.max_checkpoint_stint_lap)  # fmt: skip
            if cp is None:
                continue
            t_k, laps = cp
            s_k = laps[-1][0]
            later = [(j, y) for j, y in tgt.get(key, []) if j > s_k]
            if not later:
                continue
            rows.append({
                "session_key": key[0], "driver_number": key[1], "stint_number": key[2],
                "t_k": t_k, "s_k": s_k, "in_stint_laps": len(laps),
                "naive": instint.naive(laps, icfg.naive_laps),
                "residual": instint.mean_residual(laps, fc),
                "targets": [(j, y, fc[j]) for j, y in later],
            })  # fmt: skip
    finally:
        acc.close()
    return rows


def weight(k: int) -> tuple[float, int]:
    """``(w_k, n)`` from ``weight_season`` only (module docstring)."""
    rows = origin_rows(instint.InStintConfig.from_config().weight_season, k)
    x = np.array([r["residual"] for r in rows])
    y = np.array([np.mean([obs - f for _, obs, f in r["targets"]]) for r in rows])
    xc = x - x.mean()
    return float(xc @ (y - y.mean()) / (xc @ xc)), len(rows)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="season_instint")
    p.add_argument("--weights", action="store_true", help="w_k and n from the weight season")
    args = p.parse_args(argv)
    if args.weights:
        icfg = instint.InStintConfig.from_config()
        for k in (icfg.k, *icfg.k_descriptive):
            w, n = weight(k)
            print(f"w{k} = {w!r}  (n = {n} origins, season {icfg.weight_season})")


if __name__ == "__main__":
    main()
