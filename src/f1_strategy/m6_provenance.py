"""Per-stage provenance of the M6 runner (D21, D28 in docs/modelling_plan.md).

Every stage writes ``reports/m6_models/<stage>.json`` (tracked) with its head, the hashes of
the config, code, database tables and artefacts it read, the records of the stages it consumed
and the sha256 of each output. A consuming stage refuses unless the upstream outputs on disk
match their record and the upstream inputs match the current tree. Re-running a stage whose
own result, or a downstream check or verdict, already exists needs an explicit reason: the old
records and outputs move to ``superseded/`` and ``change_log.json`` (append-only) records it.
"""

import json
import shutil
from pathlib import Path

from f1_strategy.m6_locks import OUT_DIR, GuardError, Stage, file_sha256, git

CHANGE_LOG = f"{OUT_DIR}/change_log.json"


def record_path(repo: Path, stage: str) -> Path:
    return repo / OUT_DIR / f"{stage}.json"


def read_record(repo: Path, stage: str) -> dict | None:
    path = record_path(repo, stage)
    return json.loads(path.read_text()) if path.exists() else None


def write_record(
    repo: Path,
    stage: str,
    state: dict,
    outputs: list[Path],
    upstream: dict | None = None,
    extra: dict | None = None,
) -> dict:
    """Record a finished stage; ``state`` is the guard's current state for this run and
    ``upstream`` the consumed records' outputs (``check_upstream``)."""
    record = {
        "stage": stage,
        "head": git(repo, "rev-parse", "HEAD").strip(),
        "inputs": state,
        "upstream": upstream or {},
        "outputs": {str(p.relative_to(repo)): file_sha256(p) for p in outputs},
        **(extra or {}),
    }
    path = record_path(repo, stage)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def check_upstream(repo: Path, stage: str, stages: dict[str, Stage], state: dict) -> dict:
    """Refuse unless every consumed stage has a record whose outputs are on disk unchanged and
    whose inputs equal the current tree (code the consuming stage may change excepted)."""
    spec = stages[stage]
    problems, used = [], {}
    for up in spec.consumes:
        rec = read_record(repo, up)
        if rec is None:
            problems.append(f"{stage} needs stage {up} first")
            continue
        for rel, sha in rec["outputs"].items():
            p = repo / rel
            if not p.exists() or file_sha256(p) != sha:
                problems.append(f"output of {up} changed or missing: {rel}")
        for kind in ("config_sections", "code"):
            for key, sha in rec["inputs"].get(kind, {}).items():
                if kind == "code" and key in spec.allow:
                    continue
                if state[kind].get(key) != sha:
                    problems.append(f"{kind} {key} changed since stage {up}")
        used[up] = rec["outputs"]
    if problems:
        raise GuardError("; ".join(problems))
    return used


def _downstream(stage: str, stages: dict[str, Stage]) -> list[str]:
    out, frontier = [], [stage]
    while frontier:
        s = frontier.pop()
        for name, spec in stages.items():
            if s in spec.consumes and name not in out:
                out.append(name)
                frontier.append(name)
    return out


def prepare_rerun(
    repo: Path, stage: str, stages: dict[str, Stage], reason: str | None
) -> dict | None:
    """Before a stage runs: if its own check or verdict, or a downstream one, exists, require
    ``reason``, move the stage's and downstream records and outputs to ``superseded/`` and
    append a change-log entry. Returns the entry, or None when nothing had to move."""
    affected = [s for s in [stage, *_downstream(stage, stages)] if read_record(repo, s)]
    blocking = [s for s in affected if stages[s].verdict_like]
    if not blocking:
        return None
    if not reason:
        raise GuardError(
            f"stage {stage}: recorded results exist ({', '.join(blocking)}); "
            "rerun only with --rerun-after-verdict REASON"
        )
    head = git(repo, "rev-parse", "HEAD").strip()
    dest = repo / OUT_DIR / "superseded" / f"{stage}-{head[:7]}"
    if dest.exists():
        raise GuardError(f"{dest.relative_to(repo)} exists already")
    old = {}
    for s in affected:
        rec = read_record(repo, s)
        old[s] = rec
        for rel in [*rec["outputs"], str(record_path(repo, s).relative_to(repo))]:
            src = repo / rel
            if src.exists():
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(src, target)
    entry = {"stage": stage, "reason": reason, "head": head,
             "superseded": str(dest.relative_to(repo)), "old_records": old}  # fmt: skip
    append_change(repo, entry)
    return entry


def read_change_log(repo: Path) -> list:
    path = repo / CHANGE_LOG
    return json.loads(path.read_text()) if path.exists() else []


def append_change(repo: Path, entry: dict) -> None:
    log = read_change_log(repo)
    path = repo / CHANGE_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([*log, entry], indent=2, sort_keys=True) + "\n")


def check_change_log_append_only(repo: Path) -> None:
    """The committed change log must be a prefix of the working one."""
    if not git(repo, "ls-files", CHANGE_LOG).strip():
        return
    committed = json.loads(git(repo, "show", f"HEAD:{CHANGE_LOG}"))
    working = read_change_log(repo)
    if working[: len(committed)] != committed:
        raise GuardError(f"{CHANGE_LOG} is append-only: committed entries were changed")
