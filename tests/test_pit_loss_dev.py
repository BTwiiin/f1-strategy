"""L10 for the D14 pit-loss estimate on the development database: at three 2024 races
whose estimate uses the circuit path, every record known from the race's start on is
rewritten (tests/sql/scramble_after.sql: laps, stints, deletions, race flags, pit stops) in
a copy of the database. The race's estimate (value, level, stops used, naive) stays
bit-identical, and the next race's naive estimate, which pools the cut race, changes.

Estimates only: no pit-loss error is computed or reported here."""

import pytest
from scramble import scrambled_copy
from test_dev_data import DB, DB_DIR, DEV, _has_m3

from f1_strategy.data.access import Access
from f1_strategy.forecast.information import AsOf
from f1_strategy.forecast.pit_loss import PitLossReader

pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not _has_m3(), reason="development database with M3 tables not built"),
]
# 2024 races with a circuit estimate (a 2023 edition with usable stops), and the next race.
L10_CUTS = [(9496, 9673), (9590, 9598), (9655, 9662)]


def _estimates(db_dir, races):
    acc = Access("dev", db_dir, dev_seasons=DEV)
    try:
        info = AsOf(acc)
        reader = PitLossReader(info)
        return {r: reader.estimate_for(r) for r in races}, info.race_start(races[0])
    finally:
        acc.close()


@pytest.mark.parametrize(("race", "later"), L10_CUTS)
def test_l10_pit_loss_ignores_the_target_race_and_later_records(tmp_path, race, later):
    full, start = _estimates(DB_DIR, [race, later])
    assert full[race]["level"] == "circuit"  # the cut exercises the circuit path
    scrambled = scrambled_copy(DB, tmp_path / "scrambled", start).parent
    other, _ = _estimates(scrambled, [race, later])
    assert other[race] == full[race]
    assert other[later]["naive"] != full[later]["naive"]
