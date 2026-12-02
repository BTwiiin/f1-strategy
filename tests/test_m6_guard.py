"""M6 runner guard, lock helper and provenance (D21, D28, D46; modelling_plan.md). All tests
run on fixture repositories, never on the real lock file."""

import hashlib
import json
import subprocess
import tomllib
from pathlib import Path

import duckdb
import numpy as np
import pytest

from f1_strategy import m6_locks, m6_provenance, m6_run
from f1_strategy.m6_locks import B2_PATH, LOCK_FILE, OUT_DIR, GuardError, LockSpec, Stage

GAM = "src/f1_strategy/forecast/gam.py"
ART = "reports/m5_baselines/forecasts_2024.csv"


def _git(repo: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    return out.stdout.strip()


def _commit(repo: Path, *force: str) -> str:
    _git(repo, "add", "-A")
    for p in force:
        _git(repo, "add", "-f", p)
    _git(repo, "commit", "-q", "-m", "x", "--allow-empty")
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "config").mkdir(parents=True)
    (r / "config" / "evaluation.toml").write_text("[d9]\nsign_horizon = 10  # comment\n")
    (r / "config" / "model.toml").write_text("[gam]\ngcv_sweeps = 2\n")
    (r / "src/f1_strategy/forecast").mkdir(parents=True)
    (r / B2_PATH).write_text("X = 1\n")
    (r / "reports/m5_baselines").mkdir(parents=True)
    (r / ART).write_text("a,b\n1,2\n")
    (r / "data").mkdir()
    con = duckdb.connect(str(r / "data" / "dev.duckdb"))
    con.sql("CREATE TABLE laps AS SELECT 1 AS x")
    con.close()
    (r / ".gitignore").write_text("reports/\ndata/\n")
    _git(r, "init", "-q")
    _commit(r)
    return r


def _spec(repo: Path) -> LockSpec:
    head = _git(repo, "rev-parse", "HEAD")
    stages = {
        "s6": Stage("check", allow=(B2_PATH,)),
        "s7": Stage("forecast"),
        "s8": Stage("check", allow=(GAM,)),
        "s9": Stage("verdict", consumes=("s8",), requires_locked=(GAM,)),
        "sf": Stage("forecast"),
        "sv": Stage("verdict", consumes=("sf",)),
    }
    return LockSpec(
        {"evaluation.d9": head, "model.gam": head}, {ART: head}, {B2_PATH: head},
        {GAM: "s8"}, "data/dev.duckdb", stages,
    )  # fmt: skip


def _lock(repo: Path, spec: LockSpec) -> dict:
    (repo / LOCK_FILE).write_text(m6_locks.dump_lock(m6_locks.build_lock(repo, spec)))
    _commit(repo)
    return m6_locks.load_lock(repo)


# 1. lock helper


def test_lock_helper_round_trip_and_refusals(repo):
    spec = _spec(repo)
    lock = _lock(repo, spec)
    state = m6_locks.current_state(repo, spec, lock)
    assert {k: v["sha256"] for k, v in lock["code"].items()} == state["code"]
    assert lock["artefacts"][ART]["sha256"] == state["artefacts"][ART]
    assert m6_locks.check(repo, spec, "s7", lock) == state
    (repo / B2_PATH).write_text("X = 2\n")
    with pytest.raises(GuardError, match="clean tree"):
        m6_locks.build_lock(repo, spec)
    _commit(repo)
    with pytest.raises(GuardError, match="differs from its lock commit"):
        m6_locks.build_lock(repo, spec)


# 2. config sections


def test_config_value_change_refused_comment_change_accepted(repo):
    spec = _spec(repo)
    lock = _lock(repo, spec)
    (repo / "config/evaluation.toml").write_text("[d9]\nsign_horizon = 10  # other comment\n")
    m6_locks.check(repo, spec, "s7", lock)
    (repo / "config/evaluation.toml").write_text("[d9]\nsign_horizon = 5\n")
    with pytest.raises(GuardError, match="config section evaluation.d9 changed"):
        m6_locks.check(repo, spec, "s7", lock)


# 3. artefacts


def test_tampered_or_missing_artefact_refused(repo):
    spec = _spec(repo)
    lock = _lock(repo, spec)
    (repo / ART).write_text("a,b\n1,3\n")
    with pytest.raises(GuardError, match="pinned artefact changed"):
        m6_locks.check(repo, spec, "s7", lock)
    (repo / ART).unlink()
    with pytest.raises(GuardError, match="pinned artefact missing"):
        m6_locks.check(repo, spec, "s7", lock)


# 4. database


def test_database_digest_mismatch_refused(repo):
    spec = _spec(repo)
    lock = _lock(repo, spec)
    con = duckdb.connect(str(repo / "data" / "dev.duckdb"))
    con.sql("INSERT INTO laps VALUES (2)")
    con.close()
    with pytest.raises(GuardError, match="database table changed: laps"):
        m6_locks.check(repo, spec, "s7", lock)


# 5. code and allow-lists


def test_locked_code_change_allowed_only_in_its_stage(repo):
    spec = _spec(repo)
    lock = _lock(repo, spec)
    (repo / B2_PATH).write_text("X = 2\n")
    with pytest.raises(GuardError, match="locked code changed"):
        m6_locks.check(repo, spec, "s7", lock)
    m6_locks.check(repo, spec, "s6", lock)


# 6. provenance


def test_consumer_refuses_changed_or_missing_upstream(repo):
    spec = _spec(repo)
    lock = _lock(repo, spec)
    stages = m6_locks.lock_stages(lock)
    state = m6_locks.check(repo, spec, "sf", lock)
    with pytest.raises(GuardError, match="needs stage sf first"):
        m6_provenance.check_upstream(repo, "sv", stages, state)
    out = repo / OUT_DIR / "sf.csv"
    out.parent.mkdir(parents=True)
    out.write_text("1\n")
    m6_provenance.write_record(repo, "sf", state, [out])
    used = m6_provenance.check_upstream(repo, "sv", stages, state)
    assert used == {"sf": {f"{OUT_DIR}/sf.csv": m6_locks.file_sha256(out)}}
    out.write_text("2\n")
    with pytest.raises(GuardError, match="output of sf changed"):
        m6_provenance.check_upstream(repo, "sv", stages, state)


# 7. rerun after a verdict


def test_rerun_after_verdict_needs_flag_and_keeps_old_results(repo):
    spec = _spec(repo)
    lock = _lock(repo, spec)
    stages = m6_locks.lock_stages(lock)
    state = m6_locks.check(repo, spec, "sf", lock)
    out = repo / OUT_DIR / "sf.csv"
    out.parent.mkdir(parents=True)
    out.write_text("1\n")
    m6_provenance.write_record(repo, "sf", state, [out])
    assert m6_provenance.prepare_rerun(repo, "sf", stages, None) is None  # no verdict yet
    m6_provenance.write_record(repo, "sv", state, [], extra={"verdict": "keep"})
    with pytest.raises(GuardError, match="--rerun-after-verdict"):
        m6_provenance.prepare_rerun(repo, "sf", stages, None)
    entry = m6_provenance.prepare_rerun(repo, "sf", stages, "data erratum")
    dest = repo / entry["superseded"]
    assert (dest / OUT_DIR / "sf.csv").exists() and (dest / OUT_DIR / "sv.json").exists()
    assert not out.exists() and m6_provenance.read_record(repo, "sv") is None
    assert entry["old_records"]["sv"]["verdict"] == "keep"
    assert m6_provenance.read_change_log(repo) == [entry]


# 8. the M6-S6 exception


def test_b2_change_needs_matching_tracked_s6_record(repo):
    spec = _spec(repo)
    lock = _lock(repo, spec)
    old = lock["code"][B2_PATH]["sha256"]
    (repo / B2_PATH).write_text("X = 2  # robust\n")
    new = m6_locks.file_sha256(repo / B2_PATH)
    _commit(repo)
    with pytest.raises(GuardError, match="locked code changed"):
        m6_locks.check(repo, spec, "s7", lock)
    rec = repo / OUT_DIR / "s6.json"
    rec.parent.mkdir(parents=True)
    rec.write_text(json.dumps({"b2": {"old": old, "new": "0" * 64}}))
    _commit(repo, f"{OUT_DIR}/s6.json")
    with pytest.raises(GuardError, match="matching tracked s6 record"):
        m6_locks.check(repo, spec, "s7", lock)
    rec.write_text(json.dumps({"b2": {"old": old, "new": new}}))
    _commit(repo, f"{OUT_DIR}/s6.json")
    m6_locks.check(repo, spec, "s7", lock)
    rebuilt = m6_locks.build_lock(repo, spec)  # the S6 commit's lock keeps the old hash
    assert rebuilt["code"][B2_PATH] == {"sha256": new, "lock_commit": lock["code"][B2_PATH][
        "lock_commit"], "replaces": old}  # fmt: skip


def test_byte_identity_rule(tmp_path):
    f = tmp_path / "forecasts_2024.csv"
    f.write_text("a\n1\n")
    m6_locks.require_byte_identical(f, m6_locks.file_sha256(f))
    with pytest.raises(GuardError, match="not byte-identical"):
        m6_locks.require_byte_identical(f, "0" * 64)


# 9. generator default output (the S12 team extension must keep it)

GENERATOR_DEFAULT_SHA256 = "3dc0242338cd088a6c2dfe3a8da32dfe8958959e9e7d80a7c94d2a740e1d0c53"


def test_generator_default_output_unchanged():
    from f1_strategy.synthetic.generator import SyntheticConfig, generate_laps

    d = generate_laps(SyntheticConfig())
    h = hashlib.sha256()
    for f in ("race_id", "driver_id", "lap", "stint_id", "compound", "tyre_age",
              "is_in_lap", "is_out_lap", "lap_time"):  # fmt: skip
        h.update(f.encode())
        h.update(np.ascontiguousarray(getattr(d, f)).tobytes())
    assert h.hexdigest() == GENERATOR_DEFAULT_SHA256


# 10. static: development role only (L11 covers forecast/*.py through its glob)


def test_m6_modules_never_reference_the_other_role():
    for p in sorted(Path(m6_locks.__file__).parent.glob("m6_*.py")):
        text = p.read_text()
        assert "holdout" not in text, p.name
        assert 'Access("' not in text or 'Access("dev"' in text, p.name


# 11. clean tree for stages; change log append-only; lock-file exclusion; synthetic checks


def test_stage_refuses_dirty_tree(repo):
    spec = _spec(repo)
    _lock(repo, spec)
    (repo / "config/model.toml").write_text("[gam]\ngcv_sweeps = 2\n# edit\n")
    with pytest.raises(GuardError, match="clean tree"):
        m6_run.prepare_stage(repo, spec, "s7", None)


def test_change_log_is_append_only(repo):
    m6_provenance.append_change(repo, {"stage": "sf", "reason": "a"})
    _commit(repo, m6_provenance.CHANGE_LOG)
    m6_provenance.append_change(repo, {"stage": "sf", "reason": "b"})
    m6_provenance.check_change_log_append_only(repo)
    log = m6_provenance.read_change_log(repo)
    log[0]["reason"] = "rewritten"
    (repo / m6_provenance.CHANGE_LOG).write_text(json.dumps(log))
    with pytest.raises(GuardError, match="append-only"):
        m6_provenance.check_change_log_append_only(repo)


def test_real_change_log_is_append_only():
    m6_provenance.check_change_log_append_only(m6_locks.REPO)


def test_lock_file_is_not_a_locked_config_section():
    spec = m6_locks.real_spec()
    assert {k.split(".")[0] for k in spec.config_sections} == {"evaluation", "model"}
    assert all(not p.startswith("config/") for p in [*spec.code, *spec.artefacts])
    path = m6_locks.REPO / LOCK_FILE
    if path.exists():  # parses as TOML and holds only the lock tables
        assert set(tomllib.loads(path.read_text())) == {
            "meta", "config_sections", "artefacts", "db_tables", "code", "stages"
        }  # fmt: skip


def test_synthetic_check_rerun_and_late_lock(repo):
    spec = _spec(repo)
    (repo / GAM).write_text("G = 1\n")
    _commit(repo)
    lock = _lock(repo, spec)
    assert GAM not in lock["code"]  # not locked before its check has a record
    with pytest.raises(GuardError, match="must be locked before stage s9"):
        m6_locks.check(repo, spec, "s9", lock)
    stages = m6_locks.lock_stages(lock)
    state = m6_locks.check(repo, spec, "s8", lock)
    m6_provenance.write_record(repo, "s8", state, [], extra={"result": "pass"})
    _commit(repo, f"{OUT_DIR}/s8.json")
    lock = _lock(repo, spec)
    assert lock["code"][GAM]["locked_by_stage"] == "s8"
    m6_locks.check(repo, spec, "s9", lock)
    (repo / GAM).write_text("G = 2\n")
    with pytest.raises(GuardError, match="locked code changed"):
        m6_locks.check(repo, spec, "s9", lock)
    with pytest.raises(GuardError, match="--rerun-after-verdict"):
        m6_provenance.prepare_rerun(repo, "s8", stages, None)
    entry = m6_provenance.prepare_rerun(repo, "s8", stages, "bug in the spline basis")
    assert entry["old_records"]["s8"]["result"] == "pass"


@pytest.mark.parametrize(
    ("path", "ignored"),
    [
        (f"{OUT_DIR}/s5.json", False),
        (m6_provenance.CHANGE_LOG, False),
        (f"{OUT_DIR}/s6.json", False),
        (f"{OUT_DIR}/superseded/s8-abc1234/{OUT_DIR}/s8.json", False),
        (f"{OUT_DIR}/forecasts.csv", True),
        (f"{OUT_DIR}/superseded/s8-abc1234/{OUT_DIR}/forecasts.csv", True),
    ],
)
def test_stage_records_are_tracked_by_default(path, ignored):
    out = subprocess.run(
        ["git", "-C", str(m6_locks.REPO), "check-ignore", "-q", "--no-index", path]
    )
    assert (out.returncode == 0) is ignored
