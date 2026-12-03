"""The D9 verdict engine (M6-S4; docs/modelling_plan.md, D9, D19, D22-D25, D45).

Scoring side, pure: no I/O. ``figures`` turns the absolute errors of two models on the same
common-set target rows into the D9 inputs; ``decide`` applies D9 to them. Direction: every
difference is MAE(complex) - MAE(simpler), so the gain is minus the difference.

The paired estimates and SDs come from ``metrics.paired_mae_difference`` called exactly as the
M5 runner calls it for its paired figures (``baseline_run.stage_d``: rows at stint laps <= h,
locked bootstrap samples, seed and ``ci_level``), so M6-S5 reproduces the M5 values.

Locked at the s5 record (``m6_locks``).
"""

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from f1_strategy import config
from f1_strategy.forecast import metrics

# D23 as written, frozen by D21; not recomputed from its components.
D23_FLOOR_S = 0.0230
UNDERPOWERED = "underpowered (D19)"


@dataclass(frozen=True)
class VerdictSettings:
    """D9 settings from the locked ``[ablation]``, ``[metrics]`` and ``[d9]`` sections."""

    floor: float
    primary_horizon: int
    sign_horizon: int
    noninferiority_horizons: tuple[int, ...]
    min_race_share: float
    ci_level: float
    margin: float
    power: float
    n_boot: int
    seed: int
    first_half: tuple[int, int]
    second_half: tuple[int, int]
    zero_is_same_sign: bool

    @classmethod
    def from_config(cls, floor: float = D23_FLOOR_S) -> VerdictSettings:
        ev = config.load("evaluation")
        ab, d9 = ev["ablation"], ev["d9"]
        mc = metrics.MetricsConfig.from_config()
        return cls(
            floor=floor,
            primary_horizon=ab["primary_horizon"],
            sign_horizon=d9["sign_horizon"],
            noninferiority_horizons=mc.noninferiority_horizons,
            min_race_share=ab["min_race_share_same_sign"],
            ci_level=mc.ci_level,
            margin=mc.noninferiority_margin,
            power=mc.noninferiority_power,
            n_boot=mc.bootstrap_samples,
            seed=mc.bootstrap_seed,
            first_half=tuple(d9["first_half_rounds"]),
            second_half=tuple(d9["second_half_rounds"]),
            zero_is_same_sign=d9["zero_is_same_sign"],
        )


def power_figures(sd: dict[int, float], s: VerdictSettings) -> dict:
    """D45, descriptive only. MDE = max(floor, z_ci SD) + z_pow SD at the primary horizon, and
    the non-inferiority pass probability at zero true change, Phi(margin / SD_h - z_ci), per
    non-inferiority horizon. z_ci = ``interval_z(ci_level)`` and z_pow = Phi^-1(power), the
    sources ``noninferiority_check`` uses; D45 and N2 print them rounded (1.645, 0.842)."""
    z_ci = metrics.interval_z(s.ci_level)
    z_pow = NormalDist().inv_cdf(s.power)
    sd_p = sd[s.primary_horizon]

    def pass_prob(sd_h: float) -> float:
        # SD 0: the upper bound equals the estimate, which is 0 at zero true change.
        return NormalDist().cdf(s.margin / sd_h - z_ci) if sd_h > 0 else float(s.margin >= 0)

    return {
        "sd": dict(sd),
        "z_ci": z_ci,
        "z_pow": z_pow,
        "mde": max(s.floor, z_ci * sd_p) + z_pow * sd_p,
        "floor_binding": s.floor >= z_ci * sd_p,
        "ni_pass_probability": {h: pass_prob(sd[h]) for h in s.noninferiority_horizons},
    }


def _pooled(diff: np.ndarray) -> float | None:
    return float(diff.sum() / diff.size) if diff.size else None


def figures(
    abs_complex: np.ndarray,
    abs_simpler: np.ndarray,
    race: np.ndarray,
    stint_lap: np.ndarray,
    round_: np.ndarray,
    s: VerdictSettings,
) -> dict:
    """D9 inputs for one comparison. Arrays are aligned to the common-set target rows; ``round_``
    is each row's event-order round (D22)."""
    n = abs_complex.size
    if not all(a.size == n for a in (abs_simpler, race, stint_lap, round_)):
        raise ValueError("arrays must be aligned to the same target rows")
    lo1, hi1 = s.first_half
    lo2, hi2 = s.second_half
    in_first = (round_ >= lo1) & (round_ <= hi1)
    in_second = (round_ >= lo2) & (round_ <= hi2)
    if np.any(in_first == in_second):
        raise ValueError("every round must lie in exactly one D22 half")

    horizons = sorted({s.primary_horizon, s.sign_horizon, *s.noninferiority_horizons})
    paired = {}
    for h in horizons:
        m = stint_lap <= h
        paired[h] = metrics.paired_mae_difference(
            abs_complex[m], abs_simpler[m], race[m], s.n_boot, s.seed, s.ci_level
        )

    # D22: pooled paired differences at the sign horizon; races without targets drop out.
    m = stint_lap <= s.sign_horizon
    diff, r = abs_complex[m] - abs_simpler[m], race[m]
    races = {int(k): _pooled(diff[r == k]) for k in np.unique(r)}
    halves = {"first": _pooled(diff[in_first[m]]), "second": _pooled(diff[in_second[m]])}

    sd = {h: paired[h]["sd"] for h in horizons}
    ni_sd = {h: sd[h] for h in s.noninferiority_horizons}
    return {
        "paired": paired,
        "halves": halves,
        "races": races,
        "d45": power_figures(sd, s),
        "noninferiority_check": metrics.noninferiority_check(ni_sd, s.margin, s.ci_level, s.power),
        "label": UNDERPOWERED,  # D25: always, whatever the check says
    }


def _sign(x: float | None) -> int | None:
    return None if x is None else int(np.sign(x))


def decide(fig: dict, s: VerdictSettings) -> dict:
    """D9 on ``figures`` output. Keep iff every condition holds; the reasons list every failing
    condition. Ties: none beyond this rule, so a more complex variant is kept only if it
    passes against the simpler one."""
    p = fig["paired"][s.primary_horizon]
    gain = -p["estimate"]
    ref = _sign(gain)

    def same(diff: float | None) -> bool:
        g = _sign(None if diff is None else -diff)
        return g == ref and (g != 0 or s.zero_is_same_sign)

    race_same = {k: same(d) for k, d in fig["races"].items()}
    share = sum(race_same.values()) / len(race_same) if race_same else 0.0
    conditions = {
        "GAIN_BELOW_FLOOR": gain >= s.floor,
        "CI_INCLUDES_ZERO": p["upper"] < 0 or p["lower"] > 0,
        "HALF_SIGN": same(fig["halves"]["first"]) and same(fig["halves"]["second"]),
        "RACE_SHARE": share >= s.min_race_share,
    }
    for h in s.noninferiority_horizons:
        conditions[f"NI_H{h}"] = fig["paired"][h]["upper"] <= s.margin
    reasons = [code for code, ok in conditions.items() if not ok]
    return {
        "verdict": "drop" if reasons else "keep",
        "reasons": reasons,
        "passed": conditions,
        "gain": gain,
        "floor": s.floor,
        "race_share_same_sign": share,
        "race_same_sign": race_same,
        "label": fig["label"],
    }
