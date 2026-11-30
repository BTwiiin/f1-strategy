"""E1 (M5: B2 recovery on the generator, docs/modelling_plan.md): the pre-registered
acceptance criteria of config [e1] for the Gaussian, Student-t and AR(1) conditions. The
tyre-management variant is recorded only (synthetic/b2_recovery.py). The mu fallback (D16)
is not exercised: the generator does not slow race laps 2-5."""

import pytest

from f1_strategy.synthetic import b2_recovery

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def e1():
    return b2_recovery.run(conditions=b2_recovery.ASSERTED)


@pytest.mark.parametrize("condition", b2_recovery.ASSERTED)
def test_e1_parameters_are_recovered(e1, condition):
    params = e1[condition]["params"]
    assert {p for p, v in params.items() if not v["within_sd"]} == set()
    assert {p for p, v in params.items() if not v["bias_ok"]} == set()


@pytest.mark.parametrize("condition", b2_recovery.ASSERTED)
def test_e1_walk_forward_mae_is_close_to_the_true_parameters(e1, condition):
    assert all(e1[condition]["ratio_ok"].values()), e1[condition]["ratio"]
