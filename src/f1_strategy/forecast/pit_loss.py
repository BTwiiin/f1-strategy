"""Green-flag pit loss (D14 and its implementation note, docs/modelling_plan.md).

Loss of one usable stop: (in-lap - mean of the clean laps in_lap - 1...-3 in the in-lap's
stint) + (out-lap - mean of the clean laps out_lap + 1...+3 in the out-lap's stint), each
side with at least ``min_reference_laps`` laps; a lap outside the window never replaces a
missing one. No model and no g enter.

Estimate for race r: the median of usable stops at r's circuit in earlier dry races;
otherwise the median of all earlier usable stops, labelled ``global`` (flagged unsupported
wherever it is used). r's own stops never enter (L10). The naive estimate (descriptive) is
the global median for every race.

The core works on plain arrays (``stop_losses``, ``estimate``) so the generator and the
real data share it; ``PitLossReader`` reads the real stops and laps through ``AsOf`` as of
the target race's start.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import duckdb
import numpy as np

from f1_strategy import config
from f1_strategy.forecast.information import AsOf

LAP_COLUMNS = (
    "session_key", "driver_number", "lap_number", "stint_number", "lap_duration", "clean",
    "pit_lap_ok",
)  # fmt: skip
STOP_COLUMNS = ("session_key", "driver_number", "in_lap", "out_lap")


@dataclass(frozen=True)
class PitLossConfig:
    reference_laps: int
    min_reference_laps: int

    @classmethod
    def from_config(cls) -> PitLossConfig:
        p = config.load("model")["pit_loss"]
        return cls(reference_laps=p["reference_laps"], min_reference_laps=p["min_reference_laps"])


def stop_losses(
    stops: Mapping[str, np.ndarray], laps: Mapping[str, np.ndarray], cfg: PitLossConfig
) -> np.ndarray:
    """Loss of every stop (NaN when unusable). ``laps``: LAP_COLUMNS, ``clean`` the lap
    classification, ``pit_lap_ok`` a timed lap not under unknown or double-yellow status."""
    index = {
        (int(s), int(d), int(n)): i
        for i, (s, d, n) in enumerate(
            zip(laps["session_key"], laps["driver_number"], laps["lap_number"], strict=True)
        )
    }
    out = np.full(len(stops["in_lap"]), np.nan)
    for k, (s, d, a, b) in enumerate(zip(*(stops[c] for c in STOP_COLUMNS), strict=True)):
        s, d, a, b = int(s), int(d), int(a), int(b)
        ia, ib = index.get((s, d, a)), index.get((s, d, b))
        if ia is None or ib is None or not (laps["pit_lap_ok"][ia] and laps["pit_lap_ok"][ib]):
            continue
        sides = []
        for pit, offsets in ((ia, range(-1, -cfg.reference_laps - 1, -1)),
                             (ib, range(1, cfg.reference_laps + 1))):  # fmt: skip
            lap0, stint = int(laps["lap_number"][pit]), laps["stint_number"][pit]
            ref = [
                float(laps["lap_duration"][j])
                for o in offsets
                if (j := index.get((s, d, lap0 + o))) is not None
                and laps["clean"][j]
                and laps["stint_number"][j] == stint
            ]
            if len(ref) < cfg.min_reference_laps:
                break
            sides.append(float(laps["lap_duration"][pit]) - float(np.mean(ref)))
        else:
            out[k] = sides[0] + sides[1]
    return out


def estimate(circuit, earlier_circuits: np.ndarray, earlier_losses: np.ndarray) -> dict:
    """D14 estimate from earlier usable stops (their circuits and losses), and the naive
    global median. ``level``: ``circuit``, ``global`` or ``none`` (no earlier stop)."""
    ok = np.isfinite(earlier_losses)
    circ, loss = earlier_circuits[ok], earlier_losses[ok]
    naive = float(np.median(loss)) if loss.size else float("nan")
    at = loss[circ == circuit] if circuit is not None else loss[:0]
    if at.size:
        value, level, n = float(np.median(at)), "circuit", int(at.size)
    else:
        value, level, n = naive, "global" if loss.size else "none", int(loss.size)
    return {"value": value, "level": level, "stops_used": n, "naive": naive,
            "stops_global": int(loss.size)}  # fmt: skip


class PitLossReader:
    """Usable stops of earlier dry races and their losses, as of a race start (AsOf)."""

    def __init__(self, info: AsOf, cfg: PitLossConfig | None = None):
        self.info = info
        self.cfg = cfg or PitLossConfig.from_config()
        sessions = info.reference("sessions").filter("session_name = 'Race'")
        self.circuit = dict(sessions.project("session_key, circuit_key").fetchall())

    def history(self, race_start, exclude_session=None) -> dict[str, np.ndarray]:
        """Earlier usable stops known at ``race_start`` with circuit and loss. The target race
        is never known before its start; ``exclude_session`` removes it explicitly too."""
        dry = [
            r[0]
            for r in self.info.as_of("race_eligibility", race_start)
            .filter("dry")
            .project("session_key")
            .fetchall()
            if r[0] != exclude_session
        ]
        empty = {"session_key": np.array([]), "circuit": np.array([]), "loss": np.array([])}
        if not dry:
            return empty
        keys = duckdb.ColumnExpression("session_key").isin(*map(duckdb.ConstantExpression, dry))
        stops = (
            self.info.as_of("pit_stops", race_start)
            .filter("session_name = 'Race' AND tyre_change")
            .filter("NOT coalesce(neutralised_window, false) AND NOT coalesce(red_flag, false)")
            .filter(keys)
            .project(", ".join(STOP_COLUMNS))
            .order("session_key, driver_number, in_lap")
            .fetchall()
        )
        if not stops:
            return empty
        laps = (
            self.info.as_of("laps_clean", race_start)
            .filter("session_name = 'Race'")
            .filter(keys)
            .project(
                "session_key, driver_number, lap_number, stint_number, lap_duration, "
                "exclusion_reason IS NULL AS clean, "
                "lap_duration IS NOT NULL AND NOT coalesce(status_unknown, true) "
                "AND NOT coalesce(double_yellow, true) AS pit_lap_ok"
            )
            .fetchall()
        )
        s = {c: np.array(v) for c, v in zip(STOP_COLUMNS, zip(*stops, strict=True), strict=True)}
        lap = {c: np.array(v, dtype=object) for c, v in
               zip(LAP_COLUMNS, zip(*laps, strict=True), strict=True)}  # fmt: skip
        loss = stop_losses(s, lap, self.cfg)
        circ = np.array([self.circuit.get(int(k)) for k in s["session_key"]], dtype=object)
        return {"session_key": s["session_key"], "circuit": circ, "loss": loss}

    def estimate_for(self, session_key: int) -> dict:
        h = self.history(self.info.race_start(session_key), exclude_session=session_key)
        return estimate(self.circuit.get(session_key), h["circuit"], h["loss"])
