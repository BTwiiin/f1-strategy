"""M6-S6: the fixed-scale fallback of ``b2.fit_history`` (D4 implementation note). Converged
fits are unchanged against the pinned M5 ``b2.py``; the fallback solves the fixed-scale Huber
problem; the generator case that raised before now returns a fit."""

import subprocess
import types

import numpy as np
import pytest

from f1_strategy import config
from f1_strategy.forecast import b2
from f1_strategy.forecast.b2 import B2, B2Config
from f1_strategy.synthetic import adapter
from f1_strategy.synthetic.generator import SyntheticConfig, generate_laps

CFG = B2Config.from_config()
REPO = config.CONFIG_DIR.parent
M5_RERUN = "94f896a"  # the commit of the latest M5 rerun (the tyre-passage erratum)
# The per-race shifts of the former B2 + race recovery check ([race_update_check], removed after
# e2195bb) under which the M5 b2.py raised.
RACE_SHIFTS = {"race_offset_sd": 0.15, "race_degradation_sd": 0.01, "race_trend_sd": 0.012}
N_RACES = 41


def _old_b2() -> types.ModuleType:
    """``forecast/b2.py`` as pinned with the M5 rerun (before S6)."""
    src = subprocess.run(
        ["git", "show", f"{M5_RERUN}:src/f1_strategy/forecast/b2.py"],
        cwd=REPO, capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    mod = types.ModuleType("b2_m5")
    exec(compile(src, "b2_m5.py", "exec"), mod.__dict__)
    return mod


def _arrays(history):
    """The arrays ``B2.fit`` passes to ``fit_history`` (supported laps)."""
    from f1_strategy.forecast import support

    hist, _ = support.supported_history(history, CFG.reference_age, CFG.support)
    h = hist.laps
    group = np.array(
        [f"{s}:{d}" for s, d in zip(h["session_key"], h["driver_number"], strict=True)]
    )
    return (group, h["compound_code"].astype(str), h["tyre_age"].astype(int),
            h["lap_number"].astype(int), h["lap_duration"].astype(float))  # fmt: skip


def _history(seed: int, noise: float, n_races: int, race: int, **shifts):
    data = generate_laps(SyntheticConfig(seed=seed, n_races=n_races, noise_sd=noise, **shifts))
    return adapter.history_at(data, CFG.first_training_race_lap)(race)


def _mad_sd(r):
    return 1.4826 * np.median(np.abs(r - np.median(r)))


def _fixed_scale_reference(group, comp, age, lap, y, n_joint: int):
    """Independent dense solution: n_joint joint IRLS steps from OLS (dummies for the groups)
    give the frozen scale; then Huber's Algorithm H (modified residuals) with that scale."""
    codes = tuple(sorted(set(comp.tolist())))
    x = b2.design(comp, age, lap, codes, CFG.reference_age)
    dummies = (group[:, None] == np.unique(group)[None, :]).astype(float)
    a = np.column_stack([x, dummies])
    k = CFG.huber_k
    beta = np.linalg.lstsq(a, y, rcond=None)[0]
    for _ in range(n_joint):
        r = y - a @ beta
        s = _mad_sd(r)
        w = np.minimum(1.0, k * s / np.maximum(np.abs(r), 1e-300))
        sw = np.sqrt(w)
        beta = np.linalg.lstsq(a * sw[:, None], y * sw, rcond=None)[0]
    pinv = np.linalg.pinv(a)
    for _ in range(200_000):
        r = y - a @ beta
        step = pinv @ np.clip(r, -k * s, k * s)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-13:
            break
    else:
        raise AssertionError("reference did not converge")
    return beta[: x.shape[1]], len(codes)


def test_fallback_solves_the_fixed_scale_huber_problem(monkeypatch):
    arrays = _arrays(_history(seed=1, noise=0.39, n_races=4, race=3))
    monkeypatch.setattr(b2, "MAX_ITER", 2)
    fit = b2.fit_history(*arrays, CFG.reference_age, CFG.huber_k)
    assert fit.iterations > 2
    ref, nc = _fixed_scale_reference(*arrays, n_joint=2)
    got = [fit.delta[c] for c in fit.compounds[1:]] + [fit.d[c] for c in fit.compounds] + [fit.g]
    assert len(got) == ref.size == 2 * nc
    # Fallback vs reference: about 2e-10 s; the joint D4 fit differs by about 1.4e-5 s.
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-8)  # s


def test_converged_fits_are_byte_identical_to_the_m5_code():
    old = _old_b2()
    for seed in (0, 1, 2):
        arrays = _arrays(_history(seed=seed, noise=0.39, n_races=6, race=5))
        new_fit = b2.fit_history(*arrays, CFG.reference_age, CFG.huber_k)
        old_fit = old.fit_history(*arrays, CFG.reference_age, CFG.huber_k)
        assert new_fit.iterations <= b2.MAX_ITER
        assert repr(new_fit) == repr(old_fit)
        assert np.float64(new_fit.g).tobytes() == np.float64(old_fit.g).tobytes()


def test_generator_case_that_raised_now_returns_a_fit():
    # Seed scan 0-49 at 0.1 s noise with RACE_SHIFTS: seed 0, races 4-7, was the first case
    # where the M5 b2.py raised (no fit) in fit_history.
    arrays = _arrays(_history(seed=0, noise=0.1, n_races=N_RACES, race=4, **RACE_SHIFTS))
    with pytest.raises(RuntimeError, match="did not converge in 100 iterations"):
        _old_b2().fit_history(*arrays, CFG.reference_age, CFG.huber_k)
    fit = B2(CFG).fit(_history(seed=0, noise=0.1, n_races=N_RACES, race=4, **RACE_SHIFTS))
    assert fit is not None and fit.iterations > b2.MAX_ITER
    assert np.isfinite([fit.g, fit.scale, *fit.d.values(), *fit.delta.values()]).all()
