"""M6-S6: the stage-a compute path reproduces the pinned S7 outputs byte for byte (slow, on the
development database), and the s6 byte comparison."""

import pytest
from test_dev_data import _has_m3

from f1_strategy import baseline_run, m6_locks, m6_run
from f1_strategy.m6_locks import REPO


def test_s6_compare_raises_on_a_changed_byte():
    files = {"forecasts_2024.csv": b"a,b\r\n1,2\r\n", "b2_fits_2024.json": b"{}\n"}
    lock = {
        "artefacts": {
            f"reports/m5_baselines/{n}": {"sha256": m6_locks.sha256_bytes(b)}
            for n, b in files.items()
        }
    }
    out = m6_run.s6_compare(files, lock)
    assert all(v["pinned"] == v["recomputed"] for v in out.values())
    files["forecasts_2024.csv"] = b"a,b\r\n1,3\r\n"
    with pytest.raises(m6_run.StageError, match="forecasts_2024.csv"):
        m6_run.s6_compare(files, lock)


@pytest.mark.slow
@pytest.mark.data
@pytest.mark.skipif(not _has_m3(), reason="development database with M3 tables not built")
def test_stage_a_compute_reproduces_the_pinned_s7_outputs():
    lock = m6_locks.load_lock(REPO)
    files = baseline_run.stage_a_files(baseline_run.compute_stage_a())
    for name in ("forecasts_2024.csv", "b2_fits_2024.json", "b1_used_ages_2024.json"):
        pinned = lock["artefacts"][f"reports/m5_baselines/{name}"]["sha256"]
        assert m6_locks.sha256_bytes(files[name]) == pinned, name
        assert files[name] == (baseline_run.OUT / name).read_bytes(), name
