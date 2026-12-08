"""Team extension of the synthetic generator for the GBM check (docs/modelling_plan.md, D31
implementation notes). A separate module: ``generator.py`` is hash-locked from the M5 rerun and
stays byte-identical.

Team = driver // (drivers per team). One slope-shift pattern per team and C-code, drawn once
from ``pattern_seed`` and shared by every generator seed, not centred; each lap gains
``shift[team, c] * (age - reference_age)`` with the generator's reference age (as the
pre-registered sizing). With ``degradation_sd`` 0 (the default) the data are returned as they
are.
"""

from dataclasses import dataclass, replace

import numpy as np

from f1_strategy.synthetic.generator import SyntheticConfig, SyntheticRaceData


@dataclass(frozen=True)
class TeamConfig:
    n_teams: int = 10
    degradation_sd: float = 0.0  # s/lap per lap of tyre age; 0 = neutral
    pattern_seed: int = 10000

    def pattern(self, n_compounds: int) -> np.ndarray:
        """(n_teams, n_compounds) slope shifts."""
        rng = np.random.default_rng(self.pattern_seed)
        return rng.normal(0.0, self.degradation_sd, (self.n_teams, n_compounds))


def team_of(driver: np.ndarray, gen: SyntheticConfig, tc: TeamConfig) -> np.ndarray:
    if gen.n_drivers % tc.n_teams:
        raise ValueError("drivers must split evenly into teams")
    return np.asarray(driver).astype(int) // (gen.n_drivers // tc.n_teams)


def effect(driver, compound, age, gen: SyntheticConfig, tc: TeamConfig) -> np.ndarray:
    """The team term of the lap time at (driver, C-code, tyre age)."""
    shift = tc.pattern(len(gen.compounds))
    ci = np.array([gen.compounds.index(str(c)) for c in compound], dtype=int)
    age = np.asarray(age).astype(float)
    return shift[team_of(driver, gen, tc), ci] * (age - gen.reference_age)


def with_teams(data: SyntheticRaceData, gen: SyntheticConfig, tc: TeamConfig) -> SyntheticRaceData:
    if tc.degradation_sd == 0:
        return data
    e = effect(data.driver_id, data.compound, data.tyre_age, gen, tc)
    return replace(data, lap_time=data.lap_time + e)
