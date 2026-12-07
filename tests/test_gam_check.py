"""GAM synthetic check (D30): the summaries on fabricated seed results (no model run), the truth
on the same scale as the fits, and a slow execution test on development seeds 1000-1002 that
computes no check criterion (the recorded run on seeds 0-19 is the first look)."""

import numpy as np
import pytest

from f1_strategy.synthetic import gam_check
from f1_strategy.synthetic.gam_check import MAX_AGE, GAMCheckConfig
from f1_strategy.synthetic.generator import SyntheticConfig

CHK = GAMCheckConfig.from_config()
REF = 6


def test_true_age_effect_is_zero_at_6_and_includes_the_cliff():
    lin = gam_check.true_age_effect(SyntheticConfig(), REF)
    cliff = gam_check.true_age_effect(
        SyntheticConfig(variant="cliff", cliff_age=(10, 10, 10), cliff_slope=0.5), REF
    )
    for c, deg in zip(("C1", "C2", "C3"), (0.03, 0.05, 0.08), strict=True):
        assert lin[c][REF - 1] == 0 and cliff[c][REF - 1] == 0
        np.testing.assert_allclose(lin[c][19], deg * (20 - REF))
        np.testing.assert_allclose(cliff[c][19] - lin[c][19], 0.5 * (20 - 10 + 1))
        assert cliff[c][8] == lin[c][8]  # age 9: below the cliff


def test_variants_follow_the_config():
    v = CHK.variants()
    assert v["correct"] == {} and v["tyre_management"] == {"variant": "tyre_management"}
    assert v["cliff"] == {"variant": "cliff", "cliff_age": (10, 10, 10), "cliff_slope": 0.5}


def _seed(rng, gam_shift=0.0, a_max=(30, 28, 22)):
    ages = np.arange(1, MAX_AGE + 1, dtype=float)
    true = {c: 0.05 * (ages - REF) for c in ("C1", "C2", "C3")}
    noisy = {c: v + rng.normal(0, 0.01, v.size) + gam_shift for c, v in true.items()}
    for c in noisy:
        noisy[c][REF - 1] = 0.0
    lap = rng.integers(1, 16, 200)
    return {
        "g": {"GAM": 0.065 + rng.normal(0, 0.001), "B2": 0.065, "true": 0.065},
        "age_effect": {"GAM": noisy, "B2": true, "true": true},
        "a_max": dict(zip(("C1", "C2", "C3"), a_max, strict=True)),
        "abs_err": {"B2": np.ones(200), "GAM": np.full(200, 1.005)},
        "stint_lap": lap,
        "tyre_age": lap,
        "lambdas": {20: {"C1": 10.0, "C2": 10.0, "C3": 10.0, "lap": 1000.0}},
        "iterations": 10,
        "gam_missing": 0,
    }


def test_summarise_correct_counts_every_age_but_the_reference():
    rng = np.random.default_rng(1000)
    seeds = [_seed(rng, a_max=(30 - i % 2, 28, 22)) for i in range(20)]
    s = gam_check.summarise_correct(CHK, seeds, REF)
    assert s["comparisons"] == 1 + (29 - 1) + (28 - 1) + (22 - 1)
    assert "f:C1:6" not in s["params"] and "f:C1:29" in s["params"] and "f:C1:30" not in s["params"]
    assert s["ratio"][15] == pytest.approx(1.005) and all(s["ratio_ok"].values())
    assert set(s["worst_age_by_compound"]) == {"C1", "C2", "C3"}


def test_summarise_correct_fails_on_a_ratio_or_a_biased_age():
    rng = np.random.default_rng(1001)
    seeds = [_seed(rng) for _ in range(20)]
    for s in seeds:
        s["abs_err"]["GAM"] = np.full(200, 1.02)
    assert not gam_check.summarise_correct(CHK, seeds, REF)["passed"]
    seeds = [_seed(rng, gam_shift=0.05) for _ in range(20)]
    out = gam_check.summarise_correct(CHK, seeds, REF)
    assert not out["passed"] and out["failed_params"]


def test_summarise_cliff_uses_supported_ages_from_the_cliff_up():
    rng = np.random.default_rng(1002)
    seeds = [_seed(rng) for _ in range(20)]
    for s in seeds:
        s["age_effect"]["B2"] = {c: v + 0.3 for c, v in s["age_effect"]["true"].items()}
        s["abs_err"]["GAM"] = np.full(200, 0.9)
    out = gam_check.summarise_cliff(CHK, seeds)
    assert out["age_error_supported_ages"] == {"C1": [10, 30], "C2": [10, 28], "C3": [10, 22]}
    assert out["mae_ok"] and out["age_error_ok"] and out["passed"]
    assert out["age_error_supported"]["B2"] == pytest.approx(0.3)


@pytest.mark.slow
def test_check_executes_on_development_seeds():
    """Execution only on seeds 1000-1002: fits exist, penalties are on the grid, the truth and
    both models' age effects are finite. No ratio, tolerance or inequality is evaluated."""
    seeds = range(1000, 1000 + CHK.slow_test_seeds)
    runs = gam_check.execute(CHK, seeds)
    assert len(runs) == 3 * CHK.slow_test_seeds
    grid = set(gam_check.GAMConfig.from_config().lambda_grid)
    for r in runs:
        assert r["gam_missing"] == 0 and r["abs_err"]["GAM"].size > 0
        assert all(set(v.values()) <= grid for v in r["lambdas"].values())
        for m in ("GAM", "B2", "true"):
            assert all(np.isfinite(v).all() for v in r["age_effect"][m].values())
