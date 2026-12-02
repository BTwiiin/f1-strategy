"""Synthetic data in the forecasting harness's format (M5): origin table, history per race
and scoring-side targets, so harness and metrics run end to end without real data.

Mapping: race id -> ``session_key`` (season 2024, race order = race id), every stint k >= 2
of a driver-race is an origin (``own_laps``: its clean laps before the stint), laps 1,
in-laps and out-laps are not clean, and a target is a clean lap of the origin's stint at
stint lap <= ``max_stint_lap``. Final stints end at the chequered flag (``race_end``),
others with a green-flag stop. Every race nominates the generator's compounds, hardest first,
as HARD, MEDIUM and SOFT (``nominations``).
"""

import numpy as np

from f1_strategy.forecast.harness import HISTORY_COLUMNS, History
from f1_strategy.forecast.origins import COLUMNS, OriginConfig, object_column
from f1_strategy.synthetic.generator import SyntheticRaceData

LABELS = ("HARD", "MEDIUM", "SOFT")


def nominations(data: SyntheticRaceData) -> dict[int, dict[str, str]]:
    """Race -> {relative label: C-code}; the same nomination at every race."""
    codes = sorted(data.truth.compounds, key=lambda c: int(c.removeprefix("C")))
    if len(codes) != len(LABELS):
        raise ValueError("the synthetic nomination needs exactly three compounds")
    nom = dict(zip(LABELS, codes, strict=True))
    return {int(r): dict(nom) for r in np.unique(data.race_id)}


def clean(data: SyntheticRaceData) -> np.ndarray:
    return (data.lap > 1) & ~data.is_in_lap & ~data.is_out_lap


def _stints(data: SyntheticRaceData):
    """(race, driver, stint_number, rows) per stint, rows ordered by lap."""
    order = np.lexsort((data.lap, data.driver_id, data.race_id))
    sid = data.stint_id[order]
    bounds = np.flatnonzero(np.diff(sid)) + 1
    counter: dict[tuple[int, int], int] = {}
    for rows in np.split(order, bounds):
        key = (int(data.race_id[rows[0]]), int(data.driver_id[rows[0]]))
        counter[key] = counter.get(key, 0) + 1
        yield key[0], key[1], counter[key], rows


def origin_table(
    data: SyntheticRaceData, cfg: OriginConfig, race_laps: int
) -> dict[str, np.ndarray]:
    ok = clean(data)
    label = {c: lab for lab, c in next(iter(nominations(data).values())).items()}
    rows_out = []
    for race, driver, k, rows in _stints(data):
        if k < 2:
            continue
        lap_start = int(data.lap[rows[0]])
        before = (data.race_id == race) & (data.driver_id == driver) & ok & (data.lap < lap_start)
        order = np.argsort(data.lap[before])
        laps, times = data.lap[before][order], data.lap_time[before][order]
        own = tuple(
            (int(n), str(c), int(a), float(t))
            for n, c, a, t in zip(laps, data.compound[before][order],
                                  data.tyre_age[before][order], times, strict=True)
        )  # fmt: skip
        n_mu = int((laps >= cfg.first_training_race_lap).sum())
        remaining = race_laps - lap_start + 1
        start_age = int(data.tyre_age[rows[0]]) - 1
        code = str(data.compound[rows[0]])
        rows_out.append({
            "season": 2024, "session_key": race, "meeting_key": race, "circuit_key": race,
            "race_index": race + 1, "driver_number": driver, "stint_number": k, "t0": None,
            "lap_start": lap_start, "compound": label[code], "compound_code": code,
            "tyre_age_at_start": start_age, "new_set": start_age == 0,
            "n_clean_before": int(laps.size),
            "eligible": laps.size >= cfg.min_clean_laps_before_origin,
            "b0": float(times[-3:].mean()) if laps.size else None, "b0_n": int(min(3, laps.size)),
            "n_mu_laps": n_mu, "mu_fallback": n_mu < cfg.min_mu_laps, "race_laps": race_laps,
            "laps_remaining_at_start": remaining, "late_origin": remaining <= cfg.max_stint_lap,
            "own_laps": own,
        })  # fmt: skip
    return {c: object_column([r[c] for r in rows_out]) for c in COLUMNS}


def history_at(data: SyntheticRaceData, first_training_race_lap: int):
    """History of race r: clean laps of races before r at race lap >= the first training lap."""
    ok = clean(data) & (data.lap >= first_training_race_lap)
    stint_number = np.zeros(data.lap.size, dtype=int)
    for _, _, k, rows in _stints(data):
        stint_number[rows] = k

    def at(race) -> History:
        m = ok & (data.race_id < race)
        cols = {
            "session_key": data.race_id[m], "driver_number": data.driver_id[m],
            "stint_number": stint_number[m], "lap_number": data.lap[m],
            "compound_code": data.compound[m], "tyre_age": data.tyre_age[m],
            "lap_duration": data.lap_time[m], "available_at": np.full(m.sum(), None),
        }  # fmt: skip
        return History(None, {c: np.asarray(cols[c], dtype=object) for c in HISTORY_COLUMNS})

    return at


def race_laps(data: SyntheticRaceData, first_training_race_lap: int):
    """Current-race reader for B2 + race: clean laps of every driver of the race completed
    before the origin's out-lap (``lap < lap_start``; synthetic t0 is None), at race lap >=
    the first training lap."""
    ok = clean(data) & (data.lap >= first_training_race_lap)
    stint_number = np.zeros(data.lap.size, dtype=int)
    for _, _, k, rows in _stints(data):
        stint_number[rows] = k

    def read(session_key, t0, lap_start) -> dict[str, np.ndarray]:
        m = ok & (data.race_id == session_key) & (data.lap < lap_start)
        order = np.lexsort((data.lap[m], data.driver_id[m]))
        cols = {
            "driver_number": data.driver_id[m], "stint_number": stint_number[m],
            "lap_number": data.lap[m], "compound_code": data.compound[m],
            "tyre_age": data.tyre_age[m], "lap_duration": data.lap_time[m],
        }  # fmt: skip
        return {c: np.asarray(v[order], dtype=object) for c, v in cols.items()}

    return read


def pit_tables(data: SyntheticRaceData) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Stops and laps in the pit-loss core's format (forecast/pit_loss.py): every stop is a
    usable candidate (no neutralisation in the generator); pit laps are timed and green."""
    stint_number = np.zeros(data.lap.size, dtype=int)
    stops: dict[str, list] = {"session_key": [], "driver_number": [], "in_lap": [], "out_lap": []}
    for race, driver, k, rows in _stints(data):
        stint_number[rows] = k
        if k >= 2:
            first = int(data.lap[rows].min())
            for c, v in zip(stops, (race, driver, first - 1, first), strict=True):
                stops[c].append(v)
    laps = {
        "session_key": data.race_id, "driver_number": data.driver_id, "lap_number": data.lap,
        "stint_number": stint_number, "lap_duration": data.lap_time, "clean": clean(data),
        "pit_lap_ok": np.ones(data.lap.size, dtype=bool),
    }  # fmt: skip
    return {c: np.array(v) for c, v in stops.items()}, laps


def targets(data: SyntheticRaceData, max_stint_lap: int) -> dict[str, np.ndarray]:
    """Scoring side: clean target laps of every origin's stint with its end type."""
    ok = clean(data)
    names = ("session_key", "driver_number", "stint_number", "stint_lap", "lap_number",
             "lap_duration", "end_type")  # fmt: skip
    out: dict[str, list] = {c: [] for c in names}
    last = {}
    for race, driver, k, _ in _stints(data):
        last[(race, driver)] = max(k, last.get((race, driver), 0))
    for race, driver, k, rows in _stints(data):
        if k < 2:
            continue
        end = "race_end" if k == last[(race, driver)] else "pit_green"
        for j, r in enumerate(rows, start=1):
            if j <= max_stint_lap and ok[r]:
                for c, v in zip(
                    out,
                    (race, driver, k, j, int(data.lap[r]), float(data.lap_time[r]), end),
                    strict=True,
                ):
                    out[c].append(v)
    return {c: np.array(v, dtype=object) for c, v in out.items()}
