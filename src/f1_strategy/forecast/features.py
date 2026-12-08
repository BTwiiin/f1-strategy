"""Feature groups for the GBM (docs/modelling_plan.md, D33 and its implementation notes).

Every value is read through ``AsOf`` at the row's checkpoint ``t`` (D31): an origin's t0, a
GBM training row's stint start (stint 1: the race start). History-derived values (F2) are
as of the row's race start. Missing values stay missing (``None``).

- **F1:** ``new_set``, ``tyre_age_at_start`` from the fitted set at ``t``.
- **F4:** the last race-session track temperature available before ``t``, and its change
  against the last record available at or before ``t - 15 min``.
- **F5:** the last interval to the car ahead available before ``t`` (seconds only; lapped or
  race leader -> missing, with its kind), and the position change over the 5 laps before ``t``.
- **F6:** the practice long-run slope on the row's C-code, the compound-matched qualifying
  gap and the ATA flag; a session contributes only if it ended before ``t``.
- **F2:** the D3 gate (pooled edition pairs and the circuit-bootstrap quantile of tau2) per
  parameter, as of a race start; counts only (not admitted to the GBM, Q8b).
- **F3:** not admitted (gate, D35/s10); nothing is computed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import duckdb
import numpy as np

from f1_strategy import config
from f1_strategy.forecast import b2, harness
from f1_strategy.forecast.information import AsOf

DRY = ("SOFT", "MEDIUM", "HARD")
SOFTNESS = {"SOFT": 0, "MEDIUM": 1, "HARD": 2}
# Alternative tyre allocation weekends (docs/data_quality.md): announced before the weekend, so
# a schedule property; 2023-2024 only (2025 is reviewed in M8).
ATA_MEETINGS = frozenset({(2023, "Hungarian Grand Prix"), (2023, "Italian Grand Prix")})
F2_PARAMETERS = ("g", "d:C1", "d:C2", "d:C3", "d:C4", "d:C5")
F2_BOOTSTRAP = 2000  # circuit bootstrap of tau2, as N3 (D3)
F2_SEED = 0

F1_COLUMNS = ("new_set", "tyre_age_at_start")
F4_COLUMNS = ("track_temperature", "track_temperature_change")
F5_COLUMNS = ("gap_ahead_s", "gap_kind", "position_change")
F6_COLUMNS = ("long_run_slope", "long_run_laps", "quali_gap", "quali_compound", "ata")


@dataclass(frozen=True)
class FeatureConfig:
    temperature_change: timedelta
    position_laps: int
    long_run_band: float
    long_run_min_laps: int
    first_training_race_lap: int
    reference_age: int
    huber_k: float
    min_pooled_edition_pairs: int

    @classmethod
    def from_config(cls) -> FeatureConfig:
        model = config.load("model")
        f, b = model["features"], model["b2"]
        b2cfg = b2.B2Config.from_config()
        return cls(
            temperature_change=timedelta(minutes=f["f4_temperature_change_min"]),
            position_laps=int(f["f5_position_change_laps"]),
            long_run_band=float(f["long_run_band"]),
            long_run_min_laps=int(f["long_run_min_laps"]),
            first_training_race_lap=int(b["first_training_race_lap"]),
            reference_age=b2cfg.reference_age,
            huber_k=b2cfg.huber_k,
            min_pooled_edition_pairs=int(model["shrinkage"]["min_pooled_edition_pairs"]),
        )


def _const(v: Any) -> duckdb.Expression:
    return duckdb.ConstantExpression(v)


def _col(name: str) -> duckdb.Expression:
    return duckdb.ColumnExpression(name)


# --- checkpoints ------------------------------------------------------------------------------


def training_checkpoint(stint_number: int, race_start: datetime, out_lap_start) -> datetime | None:
    """D31: a training row's checkpoint is its stint start; stint 1: the race start."""
    return race_start if int(stint_number) == 1 else out_lap_start


def stint_starts(info: AsOf, session_key: int, t: datetime) -> dict[tuple[int, int], Any]:
    """Out-lap start (``date_start`` of the stint's first lap) per (driver, stint) known at
    ``t``; ``None`` when that lap has no start time."""
    stints = info.as_of("stints_clean", t, session_key).project(
        "driver_number, stint_number, lap_start"
    )
    starts = dict(
        ((int(d), int(n)), s)
        for d, n, s in info.as_of("laps_clean", t, session_key)
        .project("driver_number, lap_number, date_start")
        .fetchall()
    )
    return {(int(d), int(k)): starts.get((int(d), int(a))) for d, k, a in stints.fetchall()}


# --- F1, F4, F5 -------------------------------------------------------------------------------


def f1(info: AsOf, session_key: int, driver: int, stint: int, t: datetime) -> dict:
    fitted = info.fitted_set(session_key, driver, stint, t)
    if fitted is None or fitted["tyre_age_at_start"] is None:
        return {"new_set": None, "tyre_age_at_start": None}
    age = int(fitted["tyre_age_at_start"])
    return {"new_set": age == 0, "tyre_age_at_start": age}


def _last(rel: duckdb.DuckDBPyRelation, column: str):
    rows = rel.order("available_at DESC, date DESC").limit(1).project(column).fetchall()
    return rows[0][0] if rows else None


def f4(info: AsOf, session_key: int, t: datetime, cfg: FeatureConfig) -> dict:
    rel = info.as_of("weather", t, session_key).filter("track_temperature IS NOT NULL")
    now = _last(rel, "track_temperature")
    then = _last(rel.filter(_col("available_at") <= _const(t - cfg.temperature_change)),
                 "track_temperature")  # fmt: skip
    change = None if now is None or then is None else float(now) - float(then)
    return {
        "track_temperature": None if now is None else float(now),
        "track_temperature_change": change,
    }


def gap_kind(raw: str | None, seconds: float | None) -> str:
    """Kind of the last interval record: seconds, lapped (car ahead a lap or more ahead),
    leader (no car ahead), none (no record)."""
    if seconds is not None:
        return "seconds"
    if raw is None:
        return "none"
    return "leader" if raw.strip('"') in ("", "null") else "lapped"


def f5(info: AsOf, session_key: int, driver: int, t: datetime, cfg: FeatureConfig) -> dict:
    rel = info.as_of("intervals", t, session_key, driver)
    rows = (
        rel.order("available_at DESC, date DESC")
        .limit(1)
        .project("CAST(interval AS VARCHAR) AS raw, TRY_CAST(interval AS DOUBLE) AS s")
        .fetchall()
    )
    raw, seconds = rows[0] if rows else (None, None)
    kind = gap_kind(raw, seconds) if rows else "none"
    return {
        "gap_ahead_s": float(seconds) if kind == "seconds" else None,
        "gap_kind": kind,
        "position_change": position_change(info, session_key, driver, t, cfg.position_laps),
    }


def position_change(info: AsOf, session_key: int, driver: int, t: datetime, laps: int):
    """Position at the start of lap L - laps + 1 minus the last position before ``t``, with L
    the driver's last lap available before ``t`` (positive = places gained). Missing with
    fewer than ``laps`` completed laps or without a position record at either boundary."""
    known = dict(
        info.as_of("laps_clean", t, session_key, driver)
        .project("lap_number, date_start")
        .fetchall()
    )
    if not known:
        return None
    last = max(known)
    start = known.get(last - laps + 1)
    if last < laps or start is None:
        return None
    pos = info.as_of("position", t, session_key, driver)
    then = _last(pos.filter(_col("date") <= _const(start)), "position")
    now = _last(pos, "position")
    return None if then is None or now is None else int(then) - int(now)


# --- F6 ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Weekend:
    """Ungated schedule of a meeting: its sessions with end times, season and name."""

    season: int
    name: str
    sessions: tuple[tuple[int, str, datetime], ...]  # (session_key, session_name, date_end)

    def ended(self, t: datetime, prefix: str) -> list[int]:
        return [sk for sk, n, end in self.sessions
                if n.startswith(prefix) and end is not None and end < t]  # fmt: skip


def weekends(info: AsOf) -> dict[int, Weekend]:
    meetings = {
        int(k): (int(y), n)
        for k, y, n in info.reference("meetings")
        .project("meeting_key, year, meeting_name")
        .fetchall()
    }
    sessions: dict[int, list] = {}
    for mk, sk, name, end in (
        info.reference("sessions")
        .project("meeting_key, session_key, session_name, date_end")
        .fetchall()
    ):
        sessions.setdefault(int(mk), []).append((int(sk), name, end))
    return {mk: Weekend(*meetings[mk], tuple(s)) for mk, s in sessions.items() if mk in meetings}


def _laps_in(info: AsOf, t: datetime, sessions: list[int]) -> duckdb.DuckDBPyRelation:
    return (
        info.as_of("laps_clean", t)
        .filter(_col("session_key").isin(*map(_const, sessions)))
        .filter("exclusion_reason IS NULL")
        .filter(_col("compound").isin(*map(_const, DRY)))
    )


def long_run_slope(
    info: AsOf, weekend: Weekend, driver: int, code: str, t: datetime, cfg: FeatureConfig
) -> tuple[float | None, int]:
    """Lap-weighted mean of the driver's practice long-run slopes on C-code ``code``: per
    practice stint, clean dry laps within ``long_run_band`` of the stint median, at least
    ``long_run_min_laps`` of them, OLS slope on tyre age (N6). Sessions ended before ``t``."""
    sessions = weekend.ended(t, "Practice")
    if not sessions:
        return None, 0
    rows = (
        _laps_in(info, t, sessions)
        .filter(_col("driver_number") == _const(driver))
        .filter(_col("compound_code") == _const(code))
        # A fixed order: the float sums must not depend on the table's physical row order.
        .order("session_key, stint_number, lap_number")
        .project("session_key, stint_number, tyre_age, lap_duration")
        .fetchall()
    )
    stints: dict[tuple, list] = {}
    for sk, k, age, dur in rows:
        if age is not None and dur is not None:
            stints.setdefault((sk, k), []).append((float(age), float(dur)))
    slopes, weights = [], []
    for laps in stints.values():
        a, y = np.array(laps).T
        keep = np.abs(y / np.median(y) - 1) <= cfg.long_run_band
        if keep.sum() >= cfg.long_run_min_laps and np.ptp(a[keep]) > 0:
            slopes.append(np.polyfit(a[keep], y[keep], 1)[0])
            weights.append(int(keep.sum()))
    if not slopes:
        return None, 0
    return float(np.average(slopes, weights=weights)), int(sum(weights))


def quali_gap(
    info: AsOf, weekend: Weekend, driver: int, t: datetime
) -> tuple[float | None, str | None]:
    """The driver's best clean qualifying lap on their softest dry compound with a clean lap,
    relative to the best lap of any driver on that compound (N6). Sessions ended before ``t``."""
    sessions = weekend.ended(t, "Qualifying")
    if not sessions:
        return None, None
    best: dict[tuple[int, str], float] = {}
    for d, comp, dur in (
        _laps_in(info, t, sessions).project("driver_number, compound, lap_duration").fetchall()
    ):
        if dur is not None:
            key = (int(d), comp)
            best[key] = min(best.get(key, np.inf), float(dur))
    own = sorted((SOFTNESS[c], c) for d, c in best if d == driver)
    if not own:
        return None, None
    comp = own[0][1]
    field = min(v for (_, c), v in best.items() if c == comp)
    return best[(driver, comp)] / field - 1, comp


def f6(
    info: AsOf, weekend: Weekend, driver: int, code: str | None, t: datetime, cfg: FeatureConfig
) -> dict:
    slope, n = (None, 0) if code is None else long_run_slope(info, weekend, driver, code, t, cfg)
    gap, comp = quali_gap(info, weekend, driver, t)
    return {
        "long_run_slope": slope,
        "long_run_laps": n,
        "quali_gap": gap,
        "quali_compound": comp,
        "ata": (weekend.season, weekend.name) in ATA_MEETINGS,
    }


# --- F2 gate (counts only) --------------------------------------------------------------------


def race_parameters(laps: Mapping[str, np.ndarray], cfg: FeatureConfig) -> dict[int, dict]:
    """Per history race: an in-sample B2-form fit of that race alone (its g and d_c);
    races whose fit is rank-deficient are absent."""
    out = {}
    for sk in np.unique(laps["session_key"]):
        m = laps["session_key"] == sk
        fit = b2.fit_history(
            laps["driver_number"][m].astype(int),
            laps["compound_code"][m].astype(str),
            laps["tyre_age"][m].astype(int),
            laps["lap_number"][m].astype(int),
            laps["lap_duration"][m].astype(float),
            cfg.reference_age,
            cfg.huber_k,
        )
        if fit is not None:
            out[int(sk)] = {"g": fit.g, **{f"d:{c}": v for c, v in fit.d.items()}}
    return out


def edition_pairs(
    params: Mapping[int, dict], circuit: Mapping[int, tuple[int, int]], name: str
) -> tuple[np.ndarray, np.ndarray]:
    """Circuits with exactly one race carrying ``name`` in each of the two most recent
    seasons of the history (D3); empty with fewer than two seasons."""
    seasons = sorted({circuit[sk][1] for sk in params})[-2:]
    if len(seasons) < 2:
        return np.array([]), np.array([])
    by: dict[int, dict[int, list]] = {}
    for sk, p in params.items():
        ck, season = circuit[sk]
        if season in seasons and name in p:
            by.setdefault(ck, {}).setdefault(season, []).append(p[name])
    pairs = [(v[seasons[0]][0], v[seasons[1]][0]) for v in by.values()
             if len(v.get(seasons[0], [])) == 1 and len(v.get(seasons[1], [])) == 1]  # fmt: skip
    a, b = (np.array(x) for x in zip(*pairs, strict=True)) if pairs else (np.array([]),) * 2
    return a, b


def gate_open(a: np.ndarray, b: np.ndarray, min_pairs: int, rng: np.random.Generator) -> dict:
    """Both D3 conditions: at least ``min_pairs`` pooled pairs, and the 5 % circuit-bootstrap
    quantile of tau2 (covariance of the editions, clipped at 0) above zero. The bootstrap runs
    only when the pair condition holds."""
    n = int(a.size)
    out = {"pairs": n, "tau2": None, "q05": None, "open": False}
    if n < max(min_pairs, 2):
        return out
    tau2 = max(float(np.cov(a, b, ddof=1)[0, 1]), 0.0)
    idx = rng.integers(0, n, (F2_BOOTSTRAP, n))
    boot = np.array([max(float(np.cov(a[i], b[i], ddof=1)[0, 1]), 0.0)
                     if np.ptp(a[i]) > 0 and np.ptp(b[i]) > 0 else 0.0 for i in idx])  # fmt: skip
    q05 = float(np.quantile(boot, 0.05))
    return {"pairs": n, "tau2": tau2, "q05": q05, "open": q05 > 0}


def circuits(info: AsOf) -> dict[int, tuple[int, int]]:
    """Ungated: (circuit_key, season) per race session."""
    rows = info.reference("sessions").filter("session_name = 'Race'")
    return {int(sk): (int(ck), int(y))
            for sk, ck, y in rows.project("session_key, circuit_key, year").fetchall()}  # fmt: skip


def f2_gate(info: AsOf, race_start: datetime, cfg: FeatureConfig, circuit=None) -> dict:
    """The D3 gate per parameter as of ``race_start``, from the history known then (D16
    sample: earlier dry races, race lap >= 6)."""
    laps = harness.history(info, race_start, cfg.first_training_race_lap).laps
    params = race_parameters(laps, cfg) if len(laps["session_key"]) else {}
    circuit = circuit or circuits(info)
    rng = np.random.default_rng(F2_SEED)
    races = sorted({int(sk) for sk in laps["session_key"]})
    out = {"history_races": races, "fitted_races": sorted(params)}
    for name in F2_PARAMETERS:
        a, b_ = edition_pairs(params, circuit, name)
        out[name] = gate_open(a, b_, cfg.min_pooled_edition_pairs, rng)
    return out
