"""M6 locks and guard (D21, D46 in docs/modelling_plan.md).

``real_spec`` says what is locked and from which commit; the hashes live in
``config/m6_locks.toml``, written only by ``python -m f1_strategy.m6_run lock --write`` on a
clean tree. The guard compares the current tree with that file before every stage:

- config sections: sha256 of the parsed section (comments and layout do not count);
- pinned M5 artefacts: sha256 of the bytes;
- development database tables: ``build.table_digests``;
- code files: sha256 of the bytes. A file may differ only in a stage that allows it. Files
  written in M6 are locked once the stage that accepts them has a record (``_LATE``).
  ``forecast/b2.py`` may change only through stage s6, under byte-identical M5 S7 forecasts.

Module map for later stages (model code lives where its locking stage says):
verdict engine ``m6_verdict.py`` (S4), extreme-error diagnostic ``m6_diagnostics.py`` (S3),
GAM ``forecast/gam.py`` (S8), team gate ``forecast/team.py`` (S10), features
``forecast/features.py`` (S11a-c), GBM ``forecast/gbm.py`` and the generator team extension
(S12), conformal ``m6_conformal.py`` (S14b), T2 ``forecast/t2.py`` (S15). Stages are in
``m6_run.py``, which is not hash-locked as a whole.
"""

import hashlib
import json
import subprocess
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from f1_strategy.data.build import table_digests

REPO = Path(__file__).resolve().parents[2]
LOCK_FILE = "config/m6_locks.toml"
OUT_DIR = "reports/m6_models"

# M5_RERUN: the commit of the latest M5 rerun (the tyre-passage erratum; before it 2e55973,
# the restart-lap erratum).
S0A, S0B, M5_RERUN = "3619314", "a18475b", "94f896a"
FC = "src/f1_strategy/forecast/"
B2_PATH = FC + "b2.py"


class GuardError(RuntimeError):
    pass


@dataclass(frozen=True)
class Stage:
    kind: str  # "diagnostic", "forecast", "check" or "verdict"
    consumes: tuple[str, ...] = ()
    allow: tuple[str, ...] = ()  # code files that may differ from the lock in this stage
    requires_locked: tuple[str, ...] = ()  # code files that must be locked before this stage

    @property
    def verdict_like(self) -> bool:
        return self.kind in ("check", "verdict")


@dataclass(frozen=True)
class LockSpec:
    config_sections: dict[str, str]  # "file.section" -> lock commit
    artefacts: dict[str, str]  # path -> lock commit (untracked outputs)
    code: dict[str, str]  # path -> lock commit
    late_code: dict[str, str]  # path -> stage whose record locks it
    db: str | None  # database path, locked with the M5 rerun
    stages: dict[str, Stage] = field(default_factory=dict)


def _code_paths(repo: Path) -> list[str]:
    src = repo / "src" / "f1_strategy"
    files = [
        *(src / "forecast").glob("*.py"),
        *(src / "data").glob("*.py"),
        *(src / "data" / "sql").glob("*.sql"),
        *(src / "simulation").glob("*.py"),
        src / "synthetic" / "generator.py",
        src / "parameters.py",
        src / "config.py",
    ]
    return sorted(str(p.relative_to(repo)) for p in files if p.exists())


_M5_SECTIONS = {
    "model": ("tyre", "b2", "b1", "support", "shrinkage", "race_update", "pit_loss"),
    "evaluation": ("metrics", "ablation", "forecast", "intervals", "t2"),
}
_LATE = {
    # Scoring-side M6 modules, locked by the first stage that uses them for a result.
    "src/f1_strategy/m6_locks.py": "s5",
    "src/f1_strategy/m6_provenance.py": "s5",
    "src/f1_strategy/m6_verdict.py": "s5",
    "src/f1_strategy/m6_diagnostics.py": "s3",
    "src/f1_strategy/m6_conformal.py": "s14b",
    # Model code, locked by the stage that accepts it.
    FC + "gam.py": "s8",
    FC + "team.py": "s10",
    FC + "features.py": "s11c",
    FC + "gbm.py": "s12",
    FC + "t2.py": "s15",
}
_STAGES = {
    "s2": Stage("diagnostic"),
    "s3": Stage("diagnostic"),
    "s5": Stage("verdict"),
    "s6": Stage("check", allow=(B2_PATH,)),
    "s7": Stage("forecast"),
    "s8": Stage("check", allow=(FC + "gam.py",)),
    "s9": Stage("verdict", consumes=("s8",), requires_locked=(FC + "gam.py",)),
    "s10": Stage("diagnostic", allow=(FC + "team.py",)),
    "s11a": Stage("forecast", allow=(FC + "features.py",)),
    "s11b": Stage("forecast", consumes=("s11a",), allow=(FC + "features.py",)),
    "s11c": Stage("forecast", consumes=("s10", "s11b"), allow=(FC + "features.py",)),
    "s12": Stage(
        "check",
        consumes=("s11c",),
        allow=(FC + "gbm.py", "src/f1_strategy/synthetic/generator.py"),
    ),
    "s13": Stage("verdict", consumes=("s9", "s12"), requires_locked=(FC + "gbm.py",)),
    "s14a": Stage("forecast", consumes=("s7", "s13")),
    "s14b": Stage("verdict", consumes=("s14a",)),
    "s15": Stage("diagnostic", consumes=("s9",), allow=(FC + "t2.py",)),
    "s16": Stage("diagnostic", consumes=("s13",)),
    "s17": Stage("diagnostic", consumes=("s13", "s14b")),
}  # fmt: skip


def real_spec(repo: Path = REPO) -> LockSpec:
    sections = {
        "evaluation.d9": S0A,
        "evaluation.diagnostics": S0A,
        "evaluation.conformal": S0B,
        **{f"model.{s}": S0B for s in ("gam", "gbm", "features", "gam_check", "gbm_check")},
        **{f"{f}.{s}": M5_RERUN for f, ss in _M5_SECTIONS.items() for s in ss},
    }
    artefacts = {
        f"reports/m5_baselines/{n}": M5_RERUN
        for n in (
            "forecasts_2024.csv", "scored_set_2024.csv", "b2race_forecasts_2024.csv",
            "b2race_updates_2024.json", "b2_fits_2024.json", "b1_used_ages_2024.json",
            "results.json",
        )
    }  # fmt: skip
    code = {p: M5_RERUN for p in _code_paths(repo) if p not in _LATE}
    return LockSpec(sections, artefacts, code, dict(_LATE), "data/dev.duckdb", dict(_STAGES))


# --- hashing ---------------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def section_hash(section: Any) -> str:
    return sha256_bytes(json.dumps(section, sort_keys=True, separators=(",", ":")).encode())


def git(repo: Path, *args: str) -> str:
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if out.returncode != 0:
        raise GuardError(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout


def git_show_bytes(repo: Path, commit: str, path: str) -> bytes:
    out = subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{path}"], capture_output=True)
    if out.returncode != 0:
        raise GuardError(f"git show {commit}:{path} failed: {out.stderr.decode().strip()}")
    return out.stdout


def _section(repo: Path, key: str, commit: str | None = None) -> Any:
    name, sec = key.split(".", 1)
    path = f"config/{name}.toml"
    data = git_show_bytes(repo, commit, path) if commit else (repo / path).read_bytes()
    return tomllib.loads(data.decode()).get(sec)


def tree_clean(repo: Path) -> bool:
    """No modified or untracked file outside the M6 output directory."""
    status = git(repo, "status", "--porcelain", "--", ".", f":!{OUT_DIR}")
    return status.strip() == ""


def current_state(repo: Path, spec: LockSpec, lock: dict | None = None) -> dict[str, dict]:
    """Current hashes of everything the spec covers (late code included when present)."""
    code_paths = set(spec.code) | {p for p in spec.late_code if (repo / p).exists()}
    if lock:
        code_paths |= set(lock.get("code", {}))
    return {
        "config_sections": {k: section_hash(_section(repo, k)) for k in spec.config_sections},
        "artefacts": {
            p: file_sha256(repo / p) if (repo / p).exists() else None for p in spec.artefacts
        },
        "db_tables": table_digests(repo / spec.db) if spec.db else {},
        "code": {
            p: file_sha256(repo / p) if (repo / p).exists() else None for p in sorted(code_paths)
        },
    }


# --- lock file -------------------------------------------------------------------------------


def _record_exists(repo: Path, stage: str) -> bool:
    return (repo / OUT_DIR / f"{stage}.json").exists()


def _s6_record(repo: Path) -> dict | None:
    path = repo / OUT_DIR / "s6.json"
    if not path.exists() or not git(repo, "ls-files", f"{OUT_DIR}/s6.json").strip():
        return None
    return json.loads(path.read_text()).get("b2")


def build_lock(repo: Path, spec: LockSpec) -> dict:
    """The lock content for the current tree. Refuses a dirty tree, and refuses when a
    tracked entry differs from its content at the lock commit."""
    if not tree_clean(repo):
        raise GuardError("lock --write needs a clean tree")
    state = current_state(repo, spec)
    lock: dict[str, dict] = {"meta": {"head": git(repo, "rev-parse", "HEAD").strip()}}
    lock["config_sections"] = {}
    for key, commit in spec.config_sections.items():
        if section_hash(_section(repo, key, commit)) != state["config_sections"][key]:
            raise GuardError(f"config section {key} differs from its lock commit {commit}")
        lock["config_sections"][key] = {
            "sha256": state["config_sections"][key],
            "lock_commit": commit,
        }
    lock["artefacts"] = {}
    for path, commit in spec.artefacts.items():
        if state["artefacts"][path] is None:
            raise GuardError(f"pinned artefact missing: {path}")
        lock["artefacts"][path] = {"sha256": state["artefacts"][path], "lock_commit": commit}
    lock["db_tables"] = {t: {"digest": d} for t, d in sorted(state["db_tables"].items())}
    lock["code"] = {}
    s6 = _s6_record(repo)
    for path, commit in sorted(spec.code.items()):
        entry = {"sha256": state["code"][path], "lock_commit": commit}
        at_commit = sha256_bytes(git_show_bytes(repo, commit, path))
        if at_commit != entry["sha256"]:
            if path == B2_PATH and s6 and s6["old"] == at_commit and s6["new"] == entry["sha256"]:
                entry["replaces"] = at_commit
            else:
                raise GuardError(f"{path} differs from its lock commit {commit}")
        lock["code"][path] = entry
    for path, stage in sorted(spec.late_code.items()):
        if (repo / path).exists() and _record_exists(repo, stage):
            lock["code"][path] = {"sha256": state["code"][path], "locked_by_stage": stage}
    lock["stages"] = {
        name: {"kind": s.kind, "consumes": list(s.consumes), "allow": list(s.allow),
               "requires_locked": list(s.requires_locked)}
        for name, s in spec.stages.items()
    }  # fmt: skip
    return lock


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {_toml_value(x)}" for k, x in v.items()) + " }"
    raise TypeError(type(v))


def dump_lock(lock: dict) -> str:
    lines = [
        "# M6 locks (modelling_plan.md, D21 and D46). Written by",
        "# `python -m f1_strategy.m6_run lock --write` on a clean tree; never edited by hand.",
    ]
    for table, entries in lock.items():
        lines += ["", f"[{table}]"]
        lines += [f"{json.dumps(k)} = {_toml_value(v)}" for k, v in entries.items()]
    return "\n".join(lines) + "\n"


def load_lock(repo: Path) -> dict:
    path = repo / LOCK_FILE
    if not path.exists():
        raise GuardError(f"{LOCK_FILE} missing: run `lock --write` on a clean tree")
    return tomllib.loads(path.read_text())


# --- guard -----------------------------------------------------------------------------------


def lock_stages(lock: dict) -> dict[str, Stage]:
    return {
        n: Stage(s["kind"], tuple(s["consumes"]), tuple(s["allow"]), tuple(s["requires_locked"]))
        for n, s in lock.get("stages", {}).items()
    }


def check(repo: Path, spec: LockSpec, stage: str | None, lock: dict | None = None) -> dict:
    """Raise ``GuardError`` listing every violation; return the current state otherwise."""
    lock = load_lock(repo) if lock is None else lock
    stages = lock_stages(lock)
    if stage is not None and stage not in stages:
        raise GuardError(f"unknown stage {stage!r}")
    allow = set(stages[stage].allow) if stage else set()
    state = current_state(repo, spec, lock)
    problems = []
    for key, entry in lock.get("config_sections", {}).items():
        if state["config_sections"].get(key) != entry["sha256"]:
            problems.append(f"config section {key} changed")
    for path, entry in lock.get("artefacts", {}).items():
        if state["artefacts"].get(path) is None:
            problems.append(f"pinned artefact missing: {path}")
        elif state["artefacts"][path] != entry["sha256"]:
            problems.append(f"pinned artefact changed: {path}")
    for table, entry in lock.get("db_tables", {}).items():
        if state["db_tables"].get(table) != entry["digest"]:
            problems.append(f"database table changed: {table}")
    s6 = _s6_record(repo)
    for path, entry in lock.get("code", {}).items():
        now = state["code"].get(path)
        if path in allow:
            continue
        if path == B2_PATH and ("replaces" in entry or (s6 and now != entry["sha256"])):
            old = entry.get("replaces", entry["sha256"])
            if not (s6 and s6["old"] == old and s6["new"] == now):
                problems.append(f"{path} changed without a matching tracked s6 record")
            continue
        if now != entry["sha256"]:
            problems.append(f"locked code changed: {path}")
    if stage:
        for path in stages[stage].requires_locked:
            if path not in lock.get("code", {}):
                problems.append(f"{path} must be locked before stage {stage}")
    if problems:
        raise GuardError("; ".join(problems))
    return state


def require_byte_identical(path: Path, expected_sha256: str) -> None:
    """M6-S6: regenerated M5 S7 forecasts must equal the pinned file byte for byte."""
    got = file_sha256(path)
    if got != expected_sha256:
        raise GuardError(f"{path.name} not byte-identical to the pinned M5 S7 forecasts: stop")
