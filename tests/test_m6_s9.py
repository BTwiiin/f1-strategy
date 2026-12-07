"""M6-S9 under D47: record-only. The stage writes "GAM not admitted (D47)" pinned to the s8
record and never calls the GAM (every GAM entry point is patched to raise)."""

import json
import shutil

import pytest

from f1_strategy import m6_locks, m6_provenance, m6_run
from f1_strategy.forecast import gam
from f1_strategy.m6_locks import OUT_DIR, REPO, GuardError

S8_FILES = ("s8.json", "s8_gam_check.json")


def _boom(*_a, **_k):
    raise AssertionError("s9 called the GAM")


@pytest.fixture
def tmp_repo(tmp_path, monkeypatch):
    out = tmp_path / OUT_DIR
    out.mkdir(parents=True)
    for name in S8_FILES:
        shutil.copy(REPO / OUT_DIR / name, out / name)
    monkeypatch.setattr(m6_run, "REPO", tmp_path)
    monkeypatch.setattr(m6_run, "OUT", out)
    calls = []
    monkeypatch.setattr(m6_provenance, "write_record", lambda *a, **k: calls.append(a))
    for name in ("fit_history", "huber_irls", "race_terms", "pace"):
        monkeypatch.setattr(gam, name, _boom)
    monkeypatch.setattr(gam.GAM, "fit", _boom)
    monkeypatch.setattr(gam.GAM, "predict", _boom)
    return out, calls


def test_s9_records_not_admitted_without_calling_the_gam(tmp_repo):
    out, calls = tmp_repo
    m6_run.stage_s9({"state": {}, "upstream": {}})
    res = json.loads((out / "s9_gam_not_admitted.json").read_text())
    assert res["decision"] == "GAM not admitted (D47)" and res["gam_fitted"] is False
    assert res["s8_record"] == {
        f"{OUT_DIR}/s8.json": m6_locks.file_sha256(REPO / OUT_DIR / "s8.json")
    }
    assert res["s8_check"] == {
        f"{OUT_DIR}/s8_gam_check.json": m6_locks.file_sha256(REPO / OUT_DIR / "s8_gam_check.json")
    }
    assert len(calls) == 1 and calls[0][1] == "s9"


def test_s9_refuses_if_s8_passed(tmp_repo):
    out, calls = tmp_repo
    check = json.loads((out / "s8_gam_check.json").read_text())
    (out / "s8_gam_check.json").write_text(json.dumps(check | {"passed": True}))
    with pytest.raises(GuardError, match="D47"):
        m6_run.stage_s9({"state": {}, "upstream": {}})
    assert not calls and not (out / "s9_gam_not_admitted.json").exists()
