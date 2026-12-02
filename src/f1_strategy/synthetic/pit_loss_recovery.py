"""Synthetic recovery check of the D14 pit-loss estimator (docs/modelling_plan.md), with the
approved criteria of config ``[pit_loss_check]``.

- (a) without noise, every usable stop's loss equals the true pit loss plus its analytic
  tyre and trend terms, K_in (d_old - G) - K_out (d_new - G), where K_in and K_out are the
  mean lap offsets of the reference laps actually used and G is the common-trend gain
  (the trend cancels when K_in = K_out, leaving D14's 2 (d_old - d_new) for full windows);
- (b) with noise (E1 design), the mean over seeds and scored races of the global median
  estimate minus the true pit loss is within ``max_abs_bias_s``.

The generator's races are all distinct circuits, so every estimate here is global; the
circuit path is tested on constructed data (tests/test_pit_loss.py).

Run: ``uv run python -m f1_strategy.synthetic.pit_loss_recovery``.
"""

import json
from dataclasses import dataclass

import numpy as np

from f1_strategy import config
from f1_strategy.forecast.pit_loss import PitLossConfig, estimate, stop_losses
from f1_strategy.synthetic import adapter
from f1_strategy.synthetic.generator import SyntheticConfig, generate_laps


@dataclass(frozen=True)
class PitCheckConfig:
    seeds: int
    n_races: int
    history_races: int
    noise_sd: float
    exact_tolerance_s: float
    max_abs_bias_s: float

    @classmethod
    def from_config(cls) -> PitCheckConfig:
        return cls(**config.load("model")["pit_loss_check"])


def expected_losses(gen: SyntheticConfig, data, stops, laps, cfg: PitLossConfig) -> np.ndarray:
    """Noise-free loss of every stop from the true parameters and the reference laps the
    estimator uses (NaN where it finds the stop unusable)."""
    index = {
        (int(s), int(d), int(n)): i
        for i, (s, d, n) in enumerate(
            zip(laps["session_key"], laps["driver_number"], laps["lap_number"], strict=True)
        )
    }
    deg = dict(zip(gen.compounds, gen.degradation, strict=True))
    gain = gen.common_trend_gain
    out = np.full(len(stops["in_lap"]), np.nan)
    for k, (s, d, a, b) in enumerate(
        zip(*(stops[c] for c in ("session_key", "driver_number", "in_lap", "out_lap")),
            strict=True)
    ):  # fmt: skip
        offsets = []
        for pit, sign in ((index[(s, d, a)], -1), (index[(s, d, b)], 1)):
            lap0, stint = int(laps["lap_number"][pit]), laps["stint_number"][pit]
            used = [
                o
                for o in range(1, cfg.reference_laps + 1)
                if (j := index.get((s, d, lap0 + sign * o))) is not None
                and laps["clean"][j]
                and laps["stint_number"][j] == stint
            ]
            offsets.append(used)
        if min(map(len, offsets)) < cfg.min_reference_laps:
            continue
        k_in, k_out = np.mean(offsets[0]), np.mean(offsets[1])
        d_old, d_new = (
            deg[str(data.compound[index[(s, d, a)]])],
            deg[str(data.compound[index[(s, d, b)]])],
        )
        out[k] = gen.pit_loss + k_in * (d_old - gain) - k_out * (d_new - gain)
    return out


def run(chk: PitCheckConfig | None = None, seeds: int | None = None) -> dict:
    chk = chk or PitCheckConfig.from_config()
    cfg = PitLossConfig.from_config()
    n = seeds or chk.seeds

    # (a) exactness without noise (first seed's data, every stop).
    gen0 = SyntheticConfig(seed=0, n_races=chk.n_races, noise_sd=0.0)
    data0 = generate_laps(gen0)
    stops0, laps0 = adapter.pit_tables(data0)
    got = stop_losses(stops0, laps0, cfg)
    want = expected_losses(gen0, data0, stops0, laps0, cfg)
    usable = np.isfinite(got)
    exact = {
        "stops": int(len(got)),
        "usable": int(usable.sum()),
        "same_usability": bool(np.array_equal(usable, np.isfinite(want))),
        "max_abs_deviation": float(np.max(np.abs(got[usable] - want[usable]))),
    }
    exact["passed"] = (
        exact["same_usability"] and exact["max_abs_deviation"] <= chk.exact_tolerance_s
    )

    # (b) recovery with noise: global median estimate at races history_races..n_races-1.
    errors, stop_sd, per_race_sd = [], [], []
    for seed in range(n):
        gen = SyntheticConfig(seed=seed, n_races=chk.n_races, noise_sd=chk.noise_sd)
        data = generate_laps(gen)
        stops, laps = adapter.pit_tables(data)
        loss = stop_losses(stops, laps, cfg)
        races = stops["session_key"]
        err = []
        for r in range(chk.history_races, chk.n_races):
            before = races < r
            est = estimate(r, races[before], loss[before])  # circuit = race: always global
            err.append(est["value"] - gen.pit_loss)
        errors.append(err)
        stop_sd.append(float(np.nanstd(loss, ddof=1)))
        per_race_sd.append(float(np.std(err, ddof=1)))
    e = np.array(errors)
    bias = float(e.mean())
    recovery = {
        "seeds": n,
        "scored_races_per_seed": chk.n_races - chk.history_races,
        "bias": bias,
        "max_abs_bias": chk.max_abs_bias_s,
        "passed": abs(bias) <= chk.max_abs_bias_s,
        "error_sd_across_races_and_seeds": float(e.std(ddof=1)),
        "mean_per_seed_race_error_sd": float(np.mean(per_race_sd)),
        "mean_per_stop_loss_sd": float(np.mean(stop_sd)),
        "true_pit_loss": SyntheticConfig().pit_loss,
    }
    return {"exact": exact, "recovery": recovery,
            "passed": exact["passed"] and recovery["passed"]}  # fmt: skip


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
