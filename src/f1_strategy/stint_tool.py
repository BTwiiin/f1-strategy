"""Stint forecast tool: B2's lap-time forecast for one driver from a given start lap on a given
tyre, as a JSON-ready dict, for an observed origin (the driver's real pit exit) or a
hypothetical one ("if the driver pits onto compound C and starts lap L on it").

    uv run f1-strategy stint --session-key K --driver D --from-lap L --compound C
                             [--tyre-age A] [--laps N]

Both cases share one path. ``--from-lap L`` is the first lap of the stint (the out-lap). The
checkpoint ``t0`` is the start time of the driver's lap L (for an observed origin exactly the
``t0`` of ``forecast_origin_frame.sql``). B2's parameters are fitted on the history known at the
race start, as in the walk-forward evaluation; the driver level uses the driver's clean laps
known at ``t0``. Only races of a development season are accepted (``race_report.race_info``).

Two layers: ``resolve`` (scoring side: ``t0``, whether the driver ran lap L, the race's final dry
flag, whether the origin is observed) and ``forecast_at`` (``AsOf`` only). A stint the tool
cannot forecast gets a refusal with a reason instead of a number.
"""

import csv
import subprocess
from datetime import datetime

import numpy as np

from f1_strategy import config, race_report, runtime
from f1_strategy.data import sql as sqlfiles
from f1_strategy.forecast import harness, origins, scoring, support
from f1_strategy.forecast.b2 import B2, B2Config, mu_hat, race_parameters
from f1_strategy.forecast.information import AsOf
from f1_strategy.forecast.strategy import max_ages
from f1_strategy.simulation.support import a_max

BAND_FILE = runtime.REPORTS / "b2_error_quantiles_2024.csv"
BAND_LEVEL = 0.90
DRY_LABELS = ("SOFT", "MEDIUM", "HARD")
OUT_LAP_NOTE = "out-lap: includes pit-lane time; B2 is not evaluated there"
CAVEATS = {
    "model": "Forecast of the B2 model: parameters as known at the race start, driver level as "
    "known at the checkpoint. Not a statement about what the team should do.",
    "band": "Band: 5 % and 95 % empirical quantiles of B2's error (forecast - actual) by stint "
    "lap on the 2024 common scored set; marginal, not conditional on driver or compound; laps "
    "within a race are correlated. No band at stint lap 1 (the out-lap is never a scored lap).",
    "dry": "Wet check: scope check from the final race classification; a live version would need "
    "an at-checkpoint rule.",
    "hypothetical_band": "Hypothetical origin: the band was measured on origins where the driver "
    "really pitted and is not validated for hypothetical ones.",
    "hypothetical_lap": "Hypothetical origin: the driver's real lap before the start lap counts as "
    "a clean lap for the driver level, although it would have been an in-lap.",
    "horizon": "B2 was evaluated only up to stint lap 15; no band beyond it.",
    "mu_fallback": "Few clean laps at race lap >= 6 before the checkpoint: the driver level uses "
    "all of the driver's clean laps (D16).",
    "support": "The stint's last tyre age is above A_max, the largest tyre age with data support "
    "for this C-code (docs/evaluation.md, Data support): the forecast extrapolates there.",
    "prior": "This C-code is unsupported in the history window: its values come from the prior "
    "for unsupported compounds.",
}


class Refusal(Exception):
    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason, self.message = reason, message


def refused(reason: str, message: str) -> dict:
    return {"status": "refused", "reason": reason, "message": message}


def _commit() -> tuple[str, bool]:
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(runtime.REPO), *args], capture_output=True,
                              text=True, check=True).stdout.strip()  # fmt: skip

    return git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))


def band() -> dict[int, tuple[float, float]]:
    """Stint lap -> (q05, q95) of B2's error, from the committed 2024 table; stint laps without
    scored laps (stint lap 1) are absent."""
    with BAND_FILE.open() as f:
        return {int(r["stint_lap"]): (float(r["q05"]), float(r["q95"]))
                for r in csv.DictReader(f) if r["q05"]}  # fmt: skip


def resolve(session_key: int, driver: int, from_lap: int, compound: str, tyre_age: int,
            laps: int | None) -> dict:  # fmt: skip
    """Scope checks and the checkpoint, on the scoring side. Raises ``Refusal``."""
    try:
        race = race_report.race_info(session_key)
    except race_report.NotADevelopmentRace as e:
        raise Refusal("not_a_development_race",
                      f"{e}; only races of a development season are accepted") from e  # fmt: skip
    acc = runtime.access(race["season"])
    try:
        noms = support.nominations(AsOf(acc)).get(session_key, {})
        label = compound.upper()
        code = noms.get(label) if label in DRY_LABELS else label
        if code not in noms.values():
            named = ", ".join(f"{k} = {v}" for k, v in sorted(noms.items()))
            raise Refusal("not_dry_compound", f"{compound} is not a dry compound nominated for "
                          f"race {session_key} ({named})")  # fmt: skip
        if tyre_age < 0:
            raise Refusal("beyond_history_age", f"tyre age {tyre_age} is negative")
        remaining = race["laps"] - from_lap + 1
        default = min(config.load("evaluation")["forecast"]["max_stint_lap"], remaining)
        n = default if laps is None else laps
        if from_lap < 1 or remaining < 1:
            raise Refusal("beyond_race", f"lap {from_lap} is not a lap of the {race['laps']} "
                          "scheduled laps")  # fmt: skip
        if n < 1 or n > remaining:
            raise Refusal("beyond_race", f"{n} laps from lap {from_lap} do not fit in the "
                          f"{race['laps']} scheduled laps")  # fmt: skip
        params = {"s": session_key, "d": driver, "l": from_lap}
        rel = acc.con.sql(sqlfiles.load("stint_checkpoint"), params=params)
        driver_laps, t0, dry = rel.fetchall()[0]
        if driver_laps == 0:
            raise Refusal("unknown_driver", f"driver {driver} has no laps in race {session_key}")
        if t0 is None:
            raise Refusal("not_running", f"driver {driver} has no start time for lap {from_lap} "
                          f"of race {session_key}")  # fmt: skip
        if not dry:
            raise Refusal("wet_race", f"race {session_key} is not a dry race in the final "
                          "classification; B2 was evaluated on dry races only")  # fmt: skip
        observed = None
        frame = scoring.origin_frame(acc)
        mine = np.flatnonzero((frame["session_key"].astype(int) == session_key)
                              & (frame["driver_number"].astype(int) == driver))  # fmt: skip
        for i in mine:
            f = acc.fitted_set(session_key, driver, int(frame["stint_number"][i]), frame["t0"][i])
            if f and (f["lap_start"], f["compound_code"], f["tyre_age_at_start"]) == (
                    from_lap, code, tyre_age):  # fmt: skip
                observed = f
    finally:
        acc.close()
    fitted = observed or {"stint_number": 0, "lap_start": from_lap,
                          "compound": {v: k for k, v in noms.items()}[code],
                          "compound_code": code, "tyre_age_at_start": tyre_age}  # fmt: skip
    return {"race": race, "fitted": fitted, "t0": t0, "laps": n,
            "kind": "observed" if observed else "hypothetical"}  # fmt: skip


def forecast_at(season: int, session_key: int, driver: int, fitted: dict, t0: datetime,
                n: int) -> dict:  # fmt: skip
    """B2's forecast of stint laps 1..n and what it rests on, through ``AsOf`` only. Raises
    ``Refusal``."""
    ocfg, bcfg = origins.OriginConfig.from_config(), B2Config.from_config()
    code, age0 = fitted["compound_code"], int(fitted["tyre_age_at_start"])
    acc = runtime.access(season)
    try:
        info = AsOf(acc)
        noms = support.nominations(info)
        start = info.race_start(session_key)
        hist = harness.history(info, start, ocfg.first_training_race_lap)
        model = B2(bcfg, noms)
        fit = model.fit(hist)
        if fit is None:
            raise Refusal("no_b2_fit", f"no B2 fit on the history of race {session_key}")
        rp = race_parameters(fit, session_key, noms)
        if code not in rp.d:
            raise Refusal("no_compound_value", f"{code} has no B2 value (fitted or prior) in "
                          f"race {session_key}")  # fmt: skip
        ages = max_ages(hist)
        if code not in ages or age0 + n > ages[code]:
            top = ages.get(code)
            most = "" if top is None or top <= age0 else f", so at most {top - age0} laps"
            raise Refusal("beyond_history_age", f"{code} from tyre age {age0} for {n} laps reaches "
                          f"age {age0 + n}; the largest {code} age in the history is "
                          f"{top}{most}")  # fmt: skip
        schedule = origins._Schedule(info)
        feat = origins.features_at(info, session_key, driver, fitted, t0, ocfg, schedule)
        if not feat["eligible"]:
            raise Refusal("no_driver_level", f"driver {driver} has {feat['n_clean_before']} clean "
                          f"laps known at the checkpoint; at least "
                          f"{ocfg.min_clean_laps_before_origin} are needed")  # fmt: skip
        mu = mu_hat(rp, feat["own_laps"], feat["mu_fallback"], bcfg)
        if not np.isfinite(mu):
            raise Refusal("no_driver_level", f"driver {driver}'s clean laps before the checkpoint "
                          "include a C-code without a B2 value")  # fmt: skip
        table = {c: origins.object_column([v]) for c, v in
                 {"season": season, **feat}.items()}  # fmt: skip
        grid = harness.forecast_grid(table, n)
        values = np.asarray(model.predict(fit, grid), dtype=float)
        circuit = schedule.row[session_key]["circuit_key"]
        hist_races = list(dict.fromkeys(hist.laps["session_key"].tolist()))
        same_circuit = sum(schedule.row.get(int(r), {}).get("circuit_key") == circuit
                           for r in hist_races)  # fmt: skip
        prof = support.history_profile(hist, bcfg.reference_age)
    finally:
        acc.close()
    used = sum(1 for r in feat["own_laps"]
               if feat["mu_fallback"] or r[0] >= bcfg.first_training_race_lap)  # fmt: skip
    return {
        "grid": grid,
        "values": values,
        "basis": {
            "history_races": len(hist_races),
            "history_laps": len(hist.laps["session_key"]),
            "compound_value": "fitted" if code in fit.supported else "prior",
            "delta": rp.delta[code],
            "d": rp.d[code],
            "g": rp.g,
            "max_history_age": ages[code],
            "a_max": a_max(prof, code, support.thresholds()),
            "own_laps_used": used,
            "mu": mu,
            "mu_fallback": bool(feat["mu_fallback"]),
            "same_circuit_races_in_history": int(same_circuit),
        },  # fmt: skip
        "parameters_as_of": start,
    }


def forecast(session_key: int, driver: int, from_lap: int, compound: str, tyre_age: int = 0,
             laps: int | None = None) -> dict:  # fmt: skip
    """The tool's answer: a forecast or a refusal (module docstring)."""
    try:
        r = resolve(session_key, driver, from_lap, compound, tyre_age, laps)
        race, fitted, n = r["race"], r["fitted"], r["laps"]
        f = forecast_at(race["season"], session_key, driver, fitted, r["t0"], n)
    except Refusal as e:
        return refused(e.reason, e.message)
    q = band()
    rows = []
    for j, lap, age, v in zip(f["grid"]["stint_lap"], f["grid"]["lap_number"],
                              f["grid"]["tyre_age"], f["values"], strict=True):  # fmt: skip
        lo_hi = q.get(int(j))
        row = {"stint_lap": int(j), "lap_number": int(lap), "tyre_age": int(age),
               "forecast": float(v),
               "band_low": None if lo_hi is None else float(v) - lo_hi[1],
               "band_high": None if lo_hi is None else float(v) - lo_hi[0]}  # fmt: skip
        if int(j) == 1:  # the internal value stays in ``forecast_at``'s output
            row.update(forecast=None, note=OUT_LAP_NOTE)
        rows.append(row)
    keys = ["model", "band", "dry"]
    if r["kind"] == "hypothetical":
        keys += ["hypothetical_band", "hypothetical_lap"]
    if n > max(q):
        keys.append("horizon")
    if f["basis"]["mu_fallback"]:
        keys.append("mu_fallback")
    top = f["basis"]["a_max"]
    if top is None or int(fitted["tyre_age_at_start"]) + n > top:
        keys.append("support")
    if f["basis"]["compound_value"] == "prior":
        keys.append("prior")
    commit, dirty = _commit()
    return {
        "status": "ok", "model": "B2", "commit": commit, "dirty": dirty,
        "race": {"session_key": session_key, "season": race["season"],
                 "meeting": race["meeting"], "circuit": race["circuit"],
                 "race_laps": race["laps"]},
        "origin": {"driver": driver, "from_lap": from_lap, "compound": fitted["compound"],
                   "compound_code": fitted["compound_code"],
                   "tyre_age_at_start": int(fitted["tyre_age_at_start"]), "kind": r["kind"],
                   "checkpoint": r["t0"].isoformat(),
                   "parameters_as_of": f["parameters_as_of"].isoformat()},
        "laps": rows,
        "band": {"level": BAND_LEVEL, "rule": "forecast - q95 to forecast - q05 of B2's error "
                 "(forecast - actual) at the same stint lap",
                 "source": str(BAND_FILE.relative_to(runtime.REPO)), "max_stint_lap": max(q)},
        "basis": f["basis"],
        "caveats": [CAVEATS[k] for k in keys],
    }  # fmt: skip
