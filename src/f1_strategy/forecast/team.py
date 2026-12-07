"""F3 gate (docs/modelling_plan.md, D35 and its implementation notes).

- **Lineage:** ``config/reference/team_lineage.csv`` maps (season, OpenF1 ``team_name``) to a
  stable lineage id; an unmapped name raises. ``race_teams`` reads race-session ``drivers``
  rows only through ``AsOf`` (L12).
- **Two editions:** the chronological halves of the season's dry races. Each half is a
  training window with its own C-code support (D16).
- **Deviation:** per half, one joint Huber fit of B2's form with a tyre-age slope shift per
  included team x C-code cell, ``mu_ir + delta_c + (d_c + s_tc)(a - ref) - g l``; within each
  C-code the included cells' shifts sum to zero weighted by laps (absorbed into the basis),
  so ``d_c`` is the half's pooled slope. B2's IRLS loop, scale rule and fallback.
- **Cells:** a cell enters iff it has training laps in at least R races in each half and its
  C-code has at least two such cells (a lone cell's shift is fixed at 0 by the constraint).
- **Estimator:** tau2_team = covariance of the two halves' shifts over the included cells
  (ddof 1), clipped at 0 (D3's ``pooled_edition_variance``).
- **Race bootstrap:** races resampled within each half; the cell set fixed on the original
  sample; a failed draw counts as 0. Gate: the ``quantile`` of the draws > 0.
"""

from __future__ import annotations

import csv
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from f1_strategy import config
from f1_strategy.forecast import b2, support
from f1_strategy.forecast.information import AsOf
from f1_strategy.simulation.support import SupportThresholds

LINEAGE_CSV = config.CONFIG_DIR / "reference" / "team_lineage.csv"
LAP_FIELDS = ("race", "driver", "stint", "team", "compound", "age", "lap", "y")
MIN_CELLS = 3  # original sample: fewer included cells stops the stage
MIN_DRAW_CELLS = 2  # a draw with fewer entering cells has no covariance and counts as 0


class LineageError(ValueError):
    pass


class GateError(RuntimeError):
    """The original sample cannot be estimated (D35 notes: the stage stops)."""


# --- lineage (L12) ---------------------------------------------------------------------------


def load_lineage(path: Path = LINEAGE_CSV) -> dict[tuple[int, str], str]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    table: dict[tuple[int, str], str] = {}
    for r in rows:
        key = (int(r["season"]), r["team_name"])
        if key in table or not r["lineage"] or not r["source"]:
            raise LineageError(f"duplicate or incomplete lineage row {key}")
        table[key] = r["lineage"]
    return table


def lineage_of(table: Mapping[tuple[int, str], str], season: int, team_name: str | None) -> str:
    if team_name is None or (int(season), team_name) not in table:
        raise LineageError(f"no lineage for team {team_name!r} in {season}")
    return table[(int(season), team_name)]


def race_teams(
    info: AsOf, t: datetime, table: Mapping[tuple[int, str], str]
) -> dict[tuple[int, int], str]:
    """Lineage per (race session, driver) from race-session ``drivers`` rows known before ``t``."""
    rows = (
        info.as_of("drivers", t)
        .filter("session_name = 'Race'")
        .project("season, session_key, driver_number, team_name")
        .fetchall()
    )
    return {(int(sk), int(dn)): lineage_of(table, s, name) for s, sk, dn, name in rows}


# --- configuration ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateConfig:
    season: int
    quantile: float
    samples: int
    seed: int
    reference_age: int
    huber_k: float
    support: SupportThresholds

    @property
    def min_races(self) -> int:
        return self.support.min_races_per_age

    @classmethod
    def from_config(cls) -> GateConfig:
        f = config.load("model")["features"]
        b2cfg = b2.B2Config.from_config()
        return cls(
            season=int(f["f3_gate_season"]),
            quantile=float(f["f3_gate_bootstrap_quantile"]),
            samples=int(f["f3_gate_bootstrap_samples"]),
            seed=int(f["f3_gate_seed"]),
            reference_age=b2cfg.reference_age,
            huber_k=b2cfg.huber_k,
            support=b2cfg.support,
        )


# --- joint fit -------------------------------------------------------------------------------


def _irls(x: np.ndarray, y: np.ndarray, idx: np.ndarray, n: int, k: float) -> tuple:
    """B2's Huber IRLS (``b2.fit_history``), on a given design: scale re-estimated every
    iteration, then the fixed-scale fallback; raises like B2 if that fails too."""
    w = np.ones(y.size)
    coef, mu = b2._weighted_within(x, y, w, idx, n)
    for iterations in range(1, b2.MAX_ITER + 1):  # noqa: B007 (reported after the loop)
        r = y - x @ coef - mu[idx]
        scale = b2.robust_sd(r)
        if scale == 0:
            break
        w = np.minimum(1.0, k * scale / np.maximum(np.abs(r), 1e-300))
        new, mu = b2._weighted_within(x, y, w, idx, n)
        done = np.max(np.abs(new - coef)) < b2.TOL
        coef = new
        if done:
            break
    else:
        for extra in range(1, b2.MAX_ITER_FIXED + 1):  # noqa: B007
            r = y - x @ coef - mu[idx]
            w = np.minimum(1.0, k * scale / np.maximum(np.abs(r), 1e-300))
            new, mu = b2._weighted_within(x, y, w, idx, n)
            done = np.max(np.abs(new - coef)) < b2.TOL
            coef = new
            if done:
                break
        else:
            raise RuntimeError(
                f"team fit did not converge in {b2.MAX_ITER} + {b2.MAX_ITER_FIXED} iterations"
            )
        iterations = b2.MAX_ITER + extra
    return coef, iterations


def _null_basis(w: np.ndarray) -> np.ndarray:
    """Orthonormal basis (m x m-1) of {s : w . s = 0}."""
    return np.linalg.svd(w[None, :])[2][1:].T


@dataclass(frozen=True)
class HalfFit:
    shifts: dict[tuple[str, str], float]
    d: dict[str, float]
    g: float
    iterations: int
    laps: dict[tuple[str, str], int]


def fit_half(
    group: np.ndarray,
    compound: np.ndarray,
    age: np.ndarray,
    lap: np.ndarray,
    y: np.ndarray,
    team: np.ndarray,
    cells: Sequence[tuple[str, str]],
    ref: int,
    k: float,
) -> HalfFit | None:
    """Joint fit with lap-weighted sum-to-zero shifts per C-code over ``cells`` (each code in
    ``cells`` must have at least two). ``None`` if the design is rank-deficient."""
    compounds = tuple(sorted(set(compound.tolist())))
    base = b2.design(compound, age, lap, compounds, ref)
    u = age.astype(float) - ref
    cols, blocks, laps = [], [], {}
    for c in sorted({c for _, c in cells}):
        own = [cell for cell in cells if cell[1] == c]
        ind = np.column_stack([(team == t) & (compound == c) for t, _ in own]).astype(float)
        n_c = ind.sum(axis=0)
        laps |= {cell: int(n) for cell, n in zip(own, n_c, strict=True)}
        z = _null_basis(n_c)
        cols.append((ind * u[:, None]) @ z)
        blocks.append((own, z))
    x = np.column_stack([base, *cols]) if cols else base
    _, idx = np.unique(group, return_inverse=True)
    n = int(idx.max()) + 1
    counts = np.bincount(idx, minlength=n)
    centred = x - (np.column_stack([np.bincount(idx, v, n) for v in x.T]) / counts[:, None])[idx]
    if np.linalg.matrix_rank(centred) < x.shape[1]:
        return None
    coef, iterations = _irls(x, y.astype(float), idx, n, k)
    nc = len(compounds)
    d = dict(zip(compounds, coef[nc - 1 : 2 * nc - 1].tolist(), strict=True))
    shifts, pos = {}, base.shape[1]
    for own, z in blocks:
        s = z @ coef[pos : pos + z.shape[1]]
        pos += z.shape[1]
        shifts |= {cell: float(v) for cell, v in zip(own, s, strict=True)}
    return HalfFit(shifts, d, float(coef[nc * 2 - 1]), iterations, laps)


# --- halves, cells, estimator ----------------------------------------------------------------


def split_halves(races: Sequence) -> tuple[list, list]:
    """Chronological halves of the races in event order (the first gets the smaller half)."""
    h = len(races) // 2
    return list(races[:h]), list(races[h:])


def restrict_supported(laps: Mapping[str, np.ndarray], cfg: GateConfig) -> tuple[dict, list]:
    """The half's laps on C-codes supported in it (D16), and those codes."""
    stint = zip(laps["race"], laps["driver"], laps["stint"], strict=True)
    prof = support.profile(laps["compound"], laps["age"], stint, laps["race"], cfg.reference_age)
    ok = sorted(support.supported_codes(prof, cfg.support))
    keep = np.isin(laps["compound"], ok)
    return {f: v[keep] for f, v in laps.items()}, ok


def cell_races(laps: Mapping[str, np.ndarray]) -> dict[tuple[str, str], int]:
    races: dict[tuple[str, str], set] = {}
    for t, c, r in zip(laps["team"], laps["compound"], laps["race"], strict=True):
        races.setdefault((str(t), str(c)), set()).add(r)
    return {cell: len(v) for cell, v in races.items()}


def select_cells(a: Mapping, b: Mapping, min_races: int) -> tuple[list, dict]:
    """Included cells and the dropped ones with their reason, from per-half race counts."""
    dropped, kept = {}, []
    for cell in sorted(set(a) | set(b)):
        if cell not in a or cell not in b:
            dropped[cell] = "absent_from_a_half"
        elif min(a[cell], b[cell]) < min_races:
            dropped[cell] = "below_min_races"
        else:
            kept.append(cell)
    included = _codes_with_two(kept)
    for cell in kept:
        if cell not in included:
            dropped[cell] = "only_cell_of_its_code"
    return included, dropped


def _codes_with_two(cells: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    codes = [c for _, c in cells]
    return [cell for cell in cells if codes.count(cell[1]) >= 2]


def tau2_unclipped(s_a: np.ndarray, s_b: np.ndarray) -> float:
    return float(np.cov(s_a, s_b, ddof=1)[0, 1])


def pooled_edition_variance(
    x_a: np.ndarray, x_b: np.ndarray, se2_a: np.ndarray, se2_b: np.ndarray
) -> tuple[float, float]:
    """D3's estimator (``analysis.stats.pooled_edition_variance``, which forecast modules may
    not import, L11): tau2 = covariance of the two editions; sigma2_edition = (variance of
    the difference - mean sampling variance) / 2; both clipped at 0."""
    sigma2 = (np.var(x_b - x_a, ddof=1) - np.mean(se2_a + se2_b)) / 2
    return max(tau2_unclipped(x_a, x_b), 0.0), max(float(sigma2), 0.0)


def gate_rule(draws: np.ndarray, quantile: float) -> dict:
    q = float(np.quantile(draws, quantile))
    return {"q": q, "zero_draws": int(np.sum(draws <= 0)), "admitted": q > 0}


# --- the gate --------------------------------------------------------------------------------


def _half_arrays(per_race: Mapping, races: Sequence, relabel: bool) -> dict[str, np.ndarray]:
    parts = [per_race[r] for r in races]
    out = {f: np.concatenate([p[f] for p in parts]) for f in LAP_FIELDS}
    copy = np.concatenate([np.full(p["y"].size, j) for j, p in enumerate(parts)])
    key = copy if relabel else out["race"]
    out["group"] = np.array([f"{c}:{d}" for c, d in zip(key, out["driver"], strict=True)])
    return out


def _fit(h: Mapping[str, np.ndarray], cells, cfg: GateConfig) -> HalfFit | None:
    return fit_half(
        h["group"], h["compound"], h["age"], h["lap"], h["y"], h["team"], cells,
        cfg.reference_age, cfg.huber_k,
    )  # fmt: skip


def _split_by_race(laps: Mapping[str, np.ndarray]) -> dict:
    return {r: {f: v[laps["race"] == r] for f, v in laps.items()} for r in np.unique(laps["race"])}


def _draw(per_race: tuple, picks: tuple, cells: list, cfg: GateConfig) -> tuple:
    """One bootstrap draw: tau2 (0 on failure), the failure reason, and the shifts per half."""
    pairs = zip(per_race, picks, strict=True)
    halves = [_half_arrays(p, races, relabel=True) for p, races in pairs]
    present = [set(zip(h["team"].tolist(), h["compound"].tolist(), strict=True)) for h in halves]
    entering = _codes_with_two([c for c in cells if c in present[0] and c in present[1]])
    if len(entering) < MIN_DRAW_CELLS:
        return 0.0, "fewer_than_2_cells", None
    try:
        fits = [_fit(h, entering, cfg) for h in halves]
    except RuntimeError:
        return 0.0, "fit_raised", None
    if any(f is None for f in fits):
        return 0.0, "rank_deficient", None
    s = [np.array([f.shifts[c] for c in entering]) for f in fits]
    return max(tau2_unclipped(*s), 0.0), None, (entering, fits)


def run(
    laps: Mapping[str, np.ndarray],
    race_order: Sequence,
    cfg: GateConfig,
    samples: int | None = None,
) -> dict:
    """The D35 gate on one season's training laps (``LAP_FIELDS``; ``team`` is the lineage
    id, ``race`` the race key) with the dry races in event order."""
    samples = cfg.samples if samples is None else samples
    first, second = split_halves(list(race_order))
    halves, codes = [], []
    for races in (first, second):
        sel = np.isin(laps["race"], races)
        h, ok = restrict_supported({f: np.asarray(laps[f])[sel] for f in LAP_FIELDS}, cfg)
        halves.append(h)
        codes.append(ok)
    counts = [cell_races(h) for h in halves]
    cells, dropped = select_cells(counts[0], counts[1], cfg.min_races)
    if len(cells) < MIN_CELLS:
        raise GateError(f"{len(cells)} cells enter (fewer than {MIN_CELLS})")
    fits = [_fit(_half_arrays(_split_by_race(h), races, False), cells, cfg)
            for h, races in zip(halves, (first, second), strict=True)]  # fmt: skip
    if any(f is None for f in fits):
        raise GateError("the original half fit is rank-deficient")
    s_a = np.array([fits[0].shifts[c] for c in cells])
    s_b = np.array([fits[1].shifts[c] for c in cells])

    per_race = tuple(_split_by_race(h) for h in halves)
    rng = np.random.default_rng(cfg.seed)
    idx = [rng.integers(0, len(r), (samples, len(r))) for r in (first, second)]
    draws = np.zeros(samples)
    failures: dict[str, int] = {}
    boot = {c: ([], []) for c in cells}
    started = time.perf_counter()
    for b in range(samples):
        picks = ([first[i] for i in idx[0][b]], [second[i] for i in idx[1][b]])
        draws[b], why, got = _draw(per_race, picks, cells, cfg)
        if why:
            failures[why] = failures.get(why, 0) + 1
            continue
        entering, fb = got
        for c in entering:
            boot[c][0].append(fb[0].shifts[c])
            boot[c][1].append(fb[1].shifts[c])
    seconds = time.perf_counter() - started
    se2 = [np.array([np.var(boot[c][h], ddof=1) if len(boot[c][h]) > 1 else np.nan
                     for c in cells]) for h in (0, 1)]  # fmt: skip
    finite = np.isfinite(se2[0]) & np.isfinite(se2[1])
    _, sigma2 = pooled_edition_variance(s_a[finite], s_b[finite], se2[0][finite],
                                                 se2[1][finite])  # fmt: skip
    rule = gate_rule(draws, cfg.quantile)
    return {
        "verdict": "admitted" if rule["admitted"] else "not admitted (gate)",
        "tau2_team": max(tau2_unclipped(s_a, s_b), 0.0),
        "tau2_team_unclipped": tau2_unclipped(s_a, s_b),
        "sigma2_edition": sigma2,
        "cells_with_se2": int(finite.sum()),
        "quantile": cfg.quantile,
        "q": rule["q"],
        "q95": float(np.quantile(draws, 0.95)),
        "zero_draws": rule["zero_draws"],
        "failed_draws": failures,
        "samples": samples,
        "seed": cfg.seed,
        "halves": {"first": [str(r) for r in first], "second": [str(r) for r in second]},
        "supported_codes": {"first": codes[0], "second": codes[1]},
        "cells": [
            {
                "team": t,
                "code": c,
                "shift_first": float(a),
                "shift_second": float(b_),
                "se2_first": float(e1),
                "se2_second": float(e2),
                "laps_first": fits[0].laps[(t, c)],
                "laps_second": fits[1].laps[(t, c)],
                "races_first": counts[0][(t, c)],
                "races_second": counts[1][(t, c)],
            }
            for (t, c), a, b_, e1, e2 in zip(cells, s_a, s_b, se2[0], se2[1], strict=True)
        ],  # fmt: skip
        "dropped": [
            {
                "team": t,
                "code": c,
                "reason": r,
                "races_first": counts[0].get((t, c), 0),
                "races_second": counts[1].get((t, c), 0),
            }
            for (t, c), r in dropped.items()
        ],  # fmt: skip
        "fits": [{"d": f.d, "g": f.g, "iterations": f.iterations} for f in fits],
        "draws": draws.tolist(),
        "bootstrap_seconds": seconds,
    }
