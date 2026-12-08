"""2024 model comparison under docs/protocol_change.md: B0, B1, B2, GAM and GBM variants on the
M5 walk-forward origins and common scored set.

    uv run python -m f1_strategy.compare_2024

B0, B1 and B2 must reproduce ``reports/m5_baselines/forecasts_2024.csv`` exactly, and every
model must forecast every row of the common scored set; otherwise the run stops. Writes
``reports/model_comparison_2024.csv``.
"""

import csv
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

from f1_strategy import baseline_run as br
from f1_strategy import config
from f1_strategy.forecast import harness, metrics, origins, scoring, support
from f1_strategy.forecast.b1 import B1
from f1_strategy.forecast.b2 import B2
from f1_strategy.forecast.baselines import B0
from f1_strategy.forecast.gam import GAM
from f1_strategy.forecast.gbm import GBM
from f1_strategy.forecast.information import AsOf

SEASON = 2024
HORIZONS = (5, 10, 15)
DECIDING_H = 10
KEY = scoring.KEY
M6 = br.REPO / config.load("data")["reports_dir"] / "m6_models"
FEATURE_CSVS = {
    "origins": [M6 / "s11a_features_origins.csv", M6 / "s11b_features_origins.csv"],
    "training": [M6 / "s11a_features_training.csv", M6 / "s11b_features_training.csv"],
}
OUT_CSV = br.REPO / config.load("data")["reports_dir"] / "model_comparison_2024.csv"
GROUPS = {
    "F1": ("new_set", "tyre_age_at_start"),
    "F4": ("track_temperature", "track_temperature_change"),
    "F5": ("gap_ahead_s", "position_change"),
    "F6": ("long_run_slope", "long_run_laps", "quali_gap", "quali_compound", "ata"),
}
# LightGBM needs numbers: the qualifying compound as an ordinal (soft to hard), booleans as 0/1.
_COMPOUND = {"SOFT": 0.0, "MEDIUM": 1.0, "HARD": 2.0}


def encode(value) -> float:
    """A feature value as a float; missing (None or an empty CSV cell) stays NaN."""
    if value is None or value == "":
        return np.nan
    if isinstance(value, bool) or value in ("True", "False"):
        return float(value in (True, "True"))
    if value in _COMPOUND:
        return _COMPOUND[value]
    return float(value)


class FeatureTable:
    """``gbm.Features`` from per-stint feature rows: a training lap takes its stint's row, a
    grid row its origin's row, both keyed by (session_key, driver_number, stint_number); session
    keys are unique across seasons. A key without a row gives NaN."""

    def __init__(
        self,
        origin_rows: Iterable[Mapping],
        training_rows: Iterable[Mapping],
        names: Sequence[str],
    ):
        self.names = tuple(names)
        self._origin = self._index(origin_rows)
        self._training = self._index(training_rows)
        self.unmatched = {"training": 0, "forecast": 0}  # looked-up rows without a feature row

    def _index(self, rows: Iterable[Mapping]) -> dict[tuple, np.ndarray]:
        out = {}
        for r in rows:
            key = tuple(int(r[c]) for c in KEY)
            if key in out:
                raise ValueError(f"duplicate feature row {key}")
            out[key] = np.array([encode(r[c]) for c in self.names])
        return out

    def _lookup(self, kind: str, table: dict, cols: Mapping[str, np.ndarray]) -> np.ndarray:
        missing = np.full(len(self.names), np.nan)
        keys = list(zip(*(np.asarray(cols[c]).astype(int) for c in KEY), strict=True))
        self.unmatched[kind] += sum(k not in table for k in keys)
        rows = [table.get(k, missing) for k in keys]
        return np.vstack(rows) if rows else np.empty((0, len(self.names)))

    def training(self, laps: Mapping[str, np.ndarray]) -> np.ndarray:
        return self._lookup("training", self._training, laps)

    def forecast(self, grid: Mapping[str, np.ndarray]) -> np.ndarray:
        return self._lookup("forecast", self._origin, grid)

    @classmethod
    def from_csv(cls, names: Sequence[str], paths: Mapping[str, Sequence[Path]] = FEATURE_CSVS):
        """Rows of the S11 CSVs, the files of one kind joined by key."""

        def rows(kind: str) -> list[dict]:
            merged: dict[tuple, dict] = {}
            for path in paths[kind]:
                with path.open() as f:
                    for r in csv.DictReader(f):
                        merged.setdefault(tuple(int(r[c]) for c in KEY), {}).update(r)
            return list(merged.values())

        return cls(rows("origins"), rows("training"), names)


def race_order(info: AsOf):
    """Session keys in race-start order (season, then race index): session keys are not
    chronological in the development data."""
    rows = origins._Schedule(info).row
    return lambda sks: sorted(sks, key=lambda sk: (rows[sk]["season"], rows[sk]["race_index"]))


class Recorded:
    """A model whose fits are recorded (GBM window fallback and trees, per race)."""

    def __init__(self, model):
        self.model, self.name, self.uses_history = model, model.name, model.uses_history
        self.fits: list = []

    def fit(self, history):
        f = self.model.fit(history)
        self.fits.append((f.fallback, f.best_iteration))
        return f

    def predict(self, fitted, grid):
        return self.model.predict(fitted, grid)


def models(info: AsOf, feature_tables: Mapping[str, FeatureTable]) -> list:
    noms = support.nominations(info)
    order = race_order(info)
    gbms = [GBM(nominations=noms, race_order=order, name="GBM")]
    gbms += [GBM(nominations=noms, race_order=order, features=t, name=f"GBM+{g}")
             for g, t in feature_tables.items()]  # fmt: skip
    return [B0(), B1(nominations=noms), B2(nominations=noms), GAM(nominations=noms),
            *map(Recorded, gbms)]  # fmt: skip


def feature_tables() -> dict[str, FeatureTable]:
    groups = {g: FeatureTable.from_csv(cols) for g, cols in GROUPS.items()}
    groups["all"] = FeatureTable.from_csv([c for cols in GROUPS.values() for c in cols])
    return groups


def forecasts() -> tuple[dict, dict, list]:
    """Walk-forward forecasts of every model on the 2024 origins."""
    cfg = origins.OriginConfig.from_config()
    acc_s = br._access()
    try:
        frame = scoring.origin_frame(acc_s)
    finally:
        acc_s.close()
    keep = frame["season"].astype(int) == SEASON
    frame = {c: v[keep] for c, v in frame.items()}
    acc = br._access()
    try:
        info = AsOf(acc)
        table = origins.origin_table(info, frame, cfg)
        ms = models(info, feature_tables())
        history_at = harness.real_history_at(info, cfg.first_training_race_lap)
        grid, out = harness.run(table, history_at, ms, cfg.max_stint_lap)
    finally:
        acc.close()
    return grid, out, ms


def check_m5(grid: dict, out: dict) -> None:
    """B0, B1 and B2 equal the M5 forecasts on every eligible 2024 grid row, bit for bit."""
    with br.FORECASTS.open() as f:
        m5 = {(*(int(r[c]) for c in KEY), int(r["stint_lap"])): r for r in csv.DictReader(f)}
    sel = np.flatnonzero(grid["eligible"].astype(bool))
    keys = [(*(int(grid[c][k]) for c in KEY), int(grid["stint_lap"][k])) for k in sel]
    if set(keys) != set(m5):
        raise RuntimeError(f"grid rows differ from M5: {len(set(keys) ^ set(m5))} keys")
    for m in br.MODELS:
        bad = [k for k, i in zip(keys, sel, strict=True) if repr(float(out[m][i])) != m5[k][m]]
        if bad:
            raise RuntimeError(f"{m} differs from M5 on {len(bad)} rows, e.g. {bad[:3]}")


def scored_set(grid: dict, out: dict, names: Sequence[str]) -> dict[str, np.ndarray]:
    """Common scored set as M5 stage b: target laps of eligible origins in dry races with a
    forecast of every model; stops if a model misses a population row."""
    max_lap = config.load("evaluation")["forecast"]["max_stint_lap"]
    acc = br._access()
    try:
        outcome = scoring.outcomes(acc)
        target = scoring.targets(acc, max_lap)
    finally:
        acc.close()
    dry = {tuple(int(x) for x in k) for k, d, y in zip(
        zip(*(outcome[c] for c in KEY), strict=True), outcome["dry"], outcome["season"],
        strict=True) if d and int(y) == SEASON}  # fmt: skip
    elig = grid["eligible"].astype(bool)
    gk = {(*(int(grid[c][k]) for c in KEY),) for k in np.flatnonzero(elig)}
    pop = dry & gk
    sub = {c: grid[c][elig] for c in (*KEY, "stint_lap")}
    rows = np.flatnonzero(elig)
    gi, ti = scoring.align(sub, target)
    tkeys = [tuple(int(target[c][t]) for c in KEY) for t in ti]
    in_pop = np.array([k in pop for k in tkeys])
    gi, ti = rows[gi[in_pop]], ti[in_pop]
    gaps = {m: int((~np.isfinite(out[m][gi])).sum()) for m in names}
    if any(gaps.values()):
        raise RuntimeError(f"models without a forecast on population rows: {gaps}")
    return {
        "race": target["session_key"][ti].astype(int),
        "origin": np.array([hash(tkeys[t]) for t in np.flatnonzero(in_pop)]),
        "stint_lap": target["stint_lap"][ti].astype(int),
        "observed": target["lap_duration"][ti].astype(float),
        **{m: out[m][gi] for m in names},
    }


def compare(s: dict, names: Sequence[str]) -> list[dict]:
    """MAE and RMSE per model and horizon; paired MAE difference against B2 (race-cluster
    bootstrap, [metrics] settings)."""
    mc = metrics.MetricsConfig.from_config()
    sl, race = s["stint_lap"], s["race"]
    err = {m: s[m] - s["observed"] for m in names}
    rows = []
    for m in names:
        for h in HORIZONS:
            mae, rmse, n = metrics.pooled(err[m], sl, h)
            r = {"model": m, "h": h, "n": n, "mae": mae, "rmse": rmse}
            if m != "B2":
                d = metrics.paired_mae_difference(
                    np.abs(err[m][sl <= h]), np.abs(err["B2"][sl <= h]), race[sl <= h],
                    mc.bootstrap_samples, mc.bootstrap_seed, mc.ci_level,
                )  # fmt: skip
                r |= {f"diff_vs_b2_{k}": v for k, v in d.items()}
            rows.append(r)
    return rows


def winner(rows: list[dict]) -> str:
    """docs/protocol_change.md: among models whose h = 10 interval against B2 lies below 0,
    the lowest h = 10 MAE; otherwise B2."""
    at = [r for r in rows if r["h"] == DECIDING_H]
    beat = [r for r in at if r["model"] != "B2" and r["diff_vs_b2_upper"] < 0]
    return min(beat, key=lambda r: r["mae"])["model"] if beat else "B2"


def write_csv(rows: list[dict]) -> None:
    cols = ["model", "h", "n", "mae", "rmse", "diff_vs_b2_estimate", "diff_vs_b2_lower",
            "diff_vs_b2_upper", "diff_vs_b2_sd"]  # fmt: skip
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    started = time.perf_counter()
    grid, out, ms = forecasts()
    names = [m.name for m in ms]
    # The S11 rows were enumerated retrospectively; every lap and grid row the GBMs used must
    # still have one, so that a row's existence never depends on later records.
    unmatched = {m.name: m.model.features.unmatched for m in ms
                 if isinstance(m, Recorded) and m.model.features is not None}  # fmt: skip
    if any(n for u in unmatched.values() for n in u.values()):
        raise RuntimeError(f"rows without a feature row: {unmatched}")
    for m in ms:
        if isinstance(m, Recorded):
            fb = [f for f, _ in m.fits if f is not None]
            trees = [t for _, t in m.fits if t is not None]
            print(f"{m.name}: {len(m.fits)} windows, {len(fb)} equal to B2 {sorted(set(fb))}, "
                  f"trees median {np.median(trees) if trees else None}, range "
                  f"{min(trees, default=None)}-{max(trees, default=None)}")  # fmt: skip
    check_m5(grid, out)
    s = scored_set(grid, out, names)
    n_origins = len(set(s["origin"]))
    print(f"common set: {s['race'].size} target laps, {n_origins} origins, "
          f"{len(set(s['race']))} races")  # fmt: skip
    if (s["race"].size, n_origins) != (7355, 598):
        raise RuntimeError("common scored set differs from M5 (7,355 laps, 598 origins)")
    rows = compare(s, names)
    write_csv(rows)
    by = {(r["model"], r["h"]): r for r in rows}
    print("| Model | MAE h=5 | MAE h=10 | MAE h=15 | MAE - B2 at h=10 [90 %] |")
    print("|---|---|---|---|---|")
    for m in names:
        r = by[(m, DECIDING_H)]
        d = ("—" if m == "B2" else f"{r['diff_vs_b2_estimate']:+.4f} "
             f"[{r['diff_vs_b2_lower']:+.4f}, {r['diff_vs_b2_upper']:+.4f}]")  # fmt: skip
        print(f"| {m} | " + " | ".join(f"{by[(m, h)]['mae']:.4f}" for h in HORIZONS) + f" | {d} |")
    print(f"winner: {winner(rows)}")
    print(f"runtime: {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
