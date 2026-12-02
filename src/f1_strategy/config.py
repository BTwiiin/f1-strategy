"""Loading and validation of the versioned TOML configuration in ``config/``."""

import math
import tomllib
from pathlib import Path
from typing import Any

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"

# Tolerance for comparing decimal configuration values held as binary floats.
_EPS = 1e-9


def load(name: str, config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    """Load ``<config_dir>/<name>.toml``; ``name`` may contain a subdirectory."""
    with (config_dir / f"{name}.toml").open("rb") as f:
        return tomllib.load(f)


def common_trend_grid(common_trend: dict[str, Any], step: float | None = None) -> list[float]:
    """Uniform common-trend grid in s/lap.

    Range: fuel bounds widened by the track-evolution allowance, rounded outwards to
    multiples of the primary step. A finer ``step`` (resolution check) spans the same range.
    """
    primary = common_trend["step"]
    allowance = common_trend["track_evolution_allowance"]
    lo = math.floor((common_trend["fuel_gain_min"] - allowance) / primary + _EPS) * primary
    hi = math.ceil((common_trend["fuel_gain_max"] + allowance) / primary - _EPS) * primary
    step = primary if step is None else step
    n = round((hi - lo) / step)
    if not math.isclose(lo + n * step, hi, abs_tol=_EPS):
        raise ValueError(f"step {step} does not divide grid range [{lo}, {hi}]")
    return [round(lo + i * step, 10) for i in range(n + 1)]


def validate(evaluation: dict[str, Any], model: dict[str, Any]) -> None:
    """Check internal consistency of the evaluation contract; raise ``ValueError`` if violated."""
    splits = evaluation["splits"]
    groups = [set(splits[k]) for k in ("burn_in_seasons", "development_seasons", "holdout_seasons")]
    if any(a & b for i, a in enumerate(groups) for b in groups[i + 1 :]):
        raise ValueError("burn-in, development and holdout seasons must be disjoint")
    if max(groups[0] | groups[1]) >= min(groups[2]):
        raise ValueError("holdout seasons must follow all burn-in and development seasons")

    ct = model["common_trend"]
    if not ct["fuel_gain_min"] <= ct["fuel_gain_median"] <= ct["fuel_gain_max"]:
        raise ValueError("fuel_gain_median must lie within the fuel bounds")
    grid = common_trend_grid(ct)
    nearest = min(grid, key=lambda g: abs(g - ct["fuel_gain_median"]))
    if not math.isclose(ct["central_scenario"], nearest, abs_tol=_EPS):
        raise ValueError(f"central_scenario must be the grid point nearest the median ({nearest})")
    common_trend_grid(ct, ct["dev_resolution_step"])

    for section in ("decision_rule", "feasibility_gate"):
        q = evaluation[section]["regret_quantile"]
        if not 0 < q < 1:
            raise ValueError(f"{section}.regret_quantile must be in (0, 1)")
    gate = evaluation["feasibility_gate"]
    for key in ("min_decision_useful_share", "eligibility_min_green_flag_lap_share"):
        if not 0 < gate[key] <= 1:
            raise ValueError(f"feasibility_gate.{key} must be in (0, 1]")
    for key in (
        "support_min_stints_per_age",
        "support_min_races_per_age",
        "support_min_circuit_races",
    ):
        if not (isinstance(gate[key], int) and gate[key] >= 1):
            raise ValueError(f"feasibility_gate.{key} must be a positive integer")
    _validate_m5(evaluation, model)


def _check(ok: bool, name: str, rule: str) -> None:
    if not ok:
        raise ValueError(f"{name} {rule}")


def _positive_int(section: dict[str, Any], name: str, key: str, minimum: int = 1) -> None:
    value = section[key]
    _check(
        isinstance(value, int) and value >= minimum,
        f"{name}.{key}",
        f"must be an integer >= {minimum}",
    )


def _validate_m5(evaluation: dict[str, Any], model: dict[str, Any]) -> None:
    """Pre-registered M5 settings (docs/modelling_plan.md, D14-D20 and E1)."""
    ab, met = evaluation["ablation"], evaluation["metrics"]
    _check(
        ab["noninferiority_margin_s"] > 0, "ablation.noninferiority_margin_s", "must be positive"
    )
    _check(0 < ab["noninferiority_power"] < 1, "ablation.noninferiority_power", "must be in (0, 1)")
    _check(0 < ab["ci_level"] < 1, "ablation.ci_level", "must be in (0, 1)")
    _check(
        set(ab["noninferiority_horizons"]) <= set(evaluation["forecast"]["horizons"]),
        "ablation.noninferiority_horizons",
        "must be scored horizons",
    )
    _positive_int(met, "metrics", "post_stop_laps")
    _check(
        1 <= met["post_stop_min_laps"] <= met["post_stop_laps"],
        "metrics.post_stop_min_laps",
        "must be between 1 and post_stop_laps",
    )
    _check(
        met["post_stop_laps"]
        < met["post_stop_max_stint_lap"]
        <= evaluation["forecast"]["max_stint_lap"],
        "metrics.post_stop_max_stint_lap",
        "must exceed post_stop_laps and lie within the forecast window",
    )
    _positive_int(met, "metrics", "slope_min_laps", minimum=2)
    _check(
        1 <= met["censoring_common_window"] <= evaluation["forecast"]["max_stint_lap"],
        "metrics.censoring_common_window",
        "must be within the forecast window",
    )
    _positive_int(met, "metrics", "bootstrap_samples")

    _positive_int(model["b2"], "b2", "min_mu_laps")
    pit = model["pit_loss"]
    _positive_int(pit, "pit_loss", "reference_laps")
    _check(
        1 <= pit["min_reference_laps"] <= pit["reference_laps"],
        "pit_loss.min_reference_laps",
        "must be between 1 and reference_laps",
    )
    _positive_int(pit, "pit_loss", "min_stops_for_error")
    b1 = model["b1"]
    _positive_int(b1, "b1", "min_stints_per_cell")
    _positive_int(b1, "b1", "min_races_per_cell")
    _check(
        b1["min_races_per_cell"] <= b1["min_stints_per_cell"],
        "b1.min_races_per_cell",
        "cannot exceed min_stints_per_cell",
    )
    ru = model["race_update"]
    _positive_int(ru, "race_update", "min_drivers")
    _positive_int(ru, "race_update", "min_tau2_races", minimum=2)
    _positive_int(ru, "race_update", "bootstrap_samples", minimum=2)
    e1 = model["e1"]
    _positive_int(e1, "e1", "seeds", minimum=2)
    _check(e1["parameter_tolerance_sd"] > 0, "e1.parameter_tolerance_sd", "must be positive")
    _check(e1["max_mae_ratio"] >= 1, "e1.max_mae_ratio", "must be at least 1")
    _check(e1["noise_df"] > 2, "e1.noise_df", "must exceed 2 (finite variance)")
    _check(-1 < e1["noise_ar1"] < 1, "e1.noise_ar1", "must be in (-1, 1)")
    _positive_int(e1, "e1", "history_races")
    _positive_int(e1, "e1", "n_races", minimum=e1["history_races"] + 1)
    _check(e1["noise_sd"] > 0, "e1.noise_sd", "must be positive")
    pc = model["pit_loss_check"]
    _positive_int(pc, "pit_loss_check", "seeds", minimum=2)
    _positive_int(pc, "pit_loss_check", "history_races")
    _positive_int(pc, "pit_loss_check", "n_races", minimum=pc["history_races"] + 1)
    for key in ("noise_sd", "exact_tolerance_s", "max_abs_bias_s"):
        _check(pc[key] > 0, f"pit_loss_check.{key}", "must be positive")
    rc = model["race_update_check"]
    _positive_int(rc, "race_update_check", "seeds", minimum=2)
    _positive_int(rc, "race_update_check", "slow_test_seeds")
    _positive_int(rc, "race_update_check", "history_races")
    _positive_int(rc, "race_update_check", "n_races", minimum=rc["history_races"] + 1)
    _check(rc["noise_sd"] > 0, "race_update_check.noise_sd", "must be positive")
    for key in ("race_offset_sd", "race_degradation_sd", "race_trend_sd"):
        _check(rc[key] > 0, f"race_update_check.{key}", "must be positive")
    for key in ("max_mae_ratio_shifted", "max_mae_ratio_unshifted"):
        _check(rc[key] > 0, f"race_update_check.{key}", "must be positive")
