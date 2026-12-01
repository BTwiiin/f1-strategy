"""Synthetic recovery check of B2 + race (D18; docs/modelling_plan.md): the approved
criteria of config [race_update_check] on ``slow_test_seeds`` seeds. The full check
(``seeds``) is run once as a script (synthetic/b2race_recovery.py) and recorded in the
modelling plan."""

import pytest

from f1_strategy.synthetic import b2race_recovery

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def check():
    chk = b2race_recovery.CheckConfig.from_config()
    return b2race_recovery.run(chk, seeds=chk.slow_test_seeds)


@pytest.mark.parametrize("kind", b2race_recovery.KINDS)
def test_a_updated_parameters_are_closer_to_the_race_truth(check, kind):
    p = check["shifted"]["param"][kind]
    assert p["updated"] > 0 and p["closer"], p


@pytest.mark.parametrize("condition", ["shifted", "unshifted"])
def test_bc_b2_race_mae_within_the_ratio_limit(check, condition):
    c = check[condition]
    assert c["ratio_ok"], (c["ratio"], c["ratio_limit"])
