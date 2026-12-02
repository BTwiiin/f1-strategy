"""M6 runner (docs/modelling_plan.md, M6 decisions): ``python -m f1_strategy.m6_run``.

    lock --write | lock --check
    stage NAME [--rerun-after-verdict REASON]

Every stage runs the guard (``m6_locks.check``), refuses a dirty tree and the change log's
history being rewritten, checks the stages it consumes (``m6_provenance``) and handles a rerun
after a recorded check or verdict. Stages read the development database only. No stage is
implemented yet: each is added in its own M6 step.
"""

import argparse
from collections.abc import Callable
from pathlib import Path

from f1_strategy import m6_locks, m6_provenance
from f1_strategy.m6_locks import REPO, GuardError


def prepare_stage(repo: Path, spec: m6_locks.LockSpec, stage: str, reason: str | None) -> dict:
    """Everything a stage must pass before it computes anything. Returns the guard state and
    the consumed records' outputs."""
    if not m6_locks.tree_clean(repo):
        raise GuardError("stages need a clean tree (outside reports/m6_models)")
    m6_provenance.check_change_log_append_only(repo)
    lock = m6_locks.load_lock(repo)
    state = m6_locks.check(repo, spec, stage, lock)
    stages = m6_locks.lock_stages(lock)
    upstream = m6_provenance.check_upstream(repo, stage, stages, state)
    m6_provenance.prepare_rerun(repo, stage, stages, reason)
    return {"state": state, "upstream": upstream}


def _not_yet(name: str) -> Callable[[dict], None]:
    def run(ctx: dict) -> None:
        raise NotImplementedError(f"stage {name} is not implemented yet")

    return run


STAGE_RUNNERS: dict[str, Callable[[dict], None]] = {
    name: _not_yet(name) for name in m6_locks.real_spec(REPO).stages
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="m6_run")
    sub = parser.add_subparsers(dest="cmd", required=True)
    lock = sub.add_parser("lock")
    group = lock.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    run = sub.add_parser("stage")
    run.add_argument("name", choices=sorted(STAGE_RUNNERS))
    run.add_argument("--rerun-after-verdict", metavar="REASON")
    args = parser.parse_args(argv)
    spec = m6_locks.real_spec(REPO)
    if args.cmd == "lock":
        if args.write:
            text = m6_locks.dump_lock(m6_locks.build_lock(REPO, spec))
            (REPO / m6_locks.LOCK_FILE).write_text(text)
            print(f"wrote {m6_locks.LOCK_FILE}")
        else:
            m6_locks.check(REPO, spec, None)
            print("locks hold")
        return
    ctx = prepare_stage(REPO, spec, args.name, args.rerun_after_verdict)
    STAGE_RUNNERS[args.name](ctx)


if __name__ == "__main__":
    main()
