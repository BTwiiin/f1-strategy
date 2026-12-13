"""Command-line entry point: ``ingest`` and ``build`` (M2), ``season`` and ``race`` (M9),
``stint`` (stint forecast tool, JSON on stdout), ``instint`` (in-stint forecast comparison)."""

import argparse
import json
from pathlib import Path

from f1_strategy import config, race_report, runtime, season_instint, season_run, stint_tool
from f1_strategy.data import build as build_mod
from f1_strategy.data import quality
from f1_strategy.data.ingest import ingest
from f1_strategy.data.openf1 import Client, RateLimiter

REPO = config.CONFIG_DIR.parent


def role_seasons(role: str) -> list[int]:
    splits = config.load("evaluation")["splits"]
    dev = splits["burn_in_seasons"] + splits["development_seasons"]
    return dev if role == "dev" else splits["holdout_seasons"]


def cmd_ingest(args: argparse.Namespace) -> None:
    cfg = config.load("data")
    http = cfg["http"]
    client = Client(
        REPO / cfg["raw_dir"] / args.role,
        cfg["base_url"],
        RateLimiter(http["max_per_second"], http["max_per_minute"]),
        max_attempts=http["max_attempts"],
        backoff_base_s=http["backoff_base_s"],
        timeout_s=http["timeout_s"],
    )
    seasons = role_seasons(args.role)
    if args.season is not None:
        if args.season not in seasons:
            raise SystemExit(f"season {args.season} is not a {args.role} season")
        seasons = [args.season]
    ingest(client, seasons, cfg, meeting_key=args.meeting_key)
    # Holdout ingestion is sealed: report only how many requests were made.
    print(f"{client.fetched} new requests cached")


def cmd_build(args: argparse.Namespace) -> None:
    cfg = config.load("data")
    raw_dir, db_dir = REPO / cfg["raw_dir"], REPO / cfg["db_dir"]
    allowed = role_seasons("dev") + (role_seasons("holdout") if args.role == "holdout" else [])
    path = build_mod.build(
        args.role,
        raw_dir,
        db_dir,
        allowed_seasons=allowed,
        repo=REPO,
        freeze_tag=cfg["holdout"]["freeze_tag"],
    )
    print(f"built {path.relative_to(REPO)}")
    for name, digest in build_mod.table_digests(path).items():
        print(f"  {name}: {digest[:16]}")
    if args.role == "dev":
        report = REPO / cfg["reports_dir"] / "coverage_dev.md"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(
            build_mod.coverage_report(
                raw_dir / "dev", path, cfg["sessions"]["include"], cfg["endpoints"]
            )
        )
        print(f"coverage report: {report.relative_to(REPO)}")
        laps = REPO / cfg["reports_dir"] / "laps_dev.md"
        laps.write_text(quality.laps_report(path))
        print(f"lap coverage report: {laps.relative_to(REPO)}")
        failed = {k: v for k, v in quality.checks(path).items() if v}
        if failed:
            raise SystemExit(f"data checks failed: {failed}")


def cmd_season(args: argparse.Namespace) -> None:
    season_run.main(["--season", str(args.season)]
                    + ([] if args.out is None else ["--out", str(args.out)]))  # fmt: skip


def cmd_race(args: argparse.Namespace) -> None:
    out = runtime.REPORTS if args.out is None else args.out
    rep = race_report.run(args.session_key)
    out.mkdir(parents=True, exist_ok=True)
    race_report.write(rep, out)
    print(f"wrote {out / f'race_{args.session_key}.md'} and .csv")


def cmd_stint(args: argparse.Namespace) -> None:
    out = stint_tool.forecast(args.session_key, args.driver, args.from_lap, args.compound,
                              args.tyre_age, args.laps, args.after_clean_laps)  # fmt: skip
    print(json.dumps(out, indent=2))
    if out["status"] != "ok":
        raise SystemExit(2)


def cmd_instint(args: argparse.Namespace) -> None:
    out = runtime.REPORTS if args.out is None else args.out
    res = season_instint.run(args.season)
    out.mkdir(parents=True, exist_ok=True)
    season_instint.write(res, out)
    print(f"wrote {out / f'instint_{args.season}.md'} and .csv")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="f1-strategy")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ingest", help="cache OpenF1 responses for a role")
    p.add_argument("--role", choices=["dev", "holdout"], required=True)
    p.add_argument("--season", type=int, help="restrict to one season of the role")
    p.add_argument("--meeting-key", type=int, help="restrict to one meeting (validation run)")
    p.set_defaults(func=cmd_ingest)
    p = sub.add_parser("build", help="rebuild the role's DuckDB from the raw cache (offline)")
    p.add_argument("--role", choices=["dev", "holdout"], required=True)
    p.set_defaults(func=cmd_build)
    p = sub.add_parser("season", help="model comparison, strategy and pit loss of one season")
    p.add_argument("--season", type=int, required=True)
    p.add_argument("--out", type=Path, help="output directory (default: reports/)")
    p.set_defaults(func=cmd_season)
    p = sub.add_parser("race", help="report of one development race")
    p.add_argument("--session-key", type=int, required=True)
    p.add_argument("--out", type=Path, help="output directory (default: reports/)")
    p.set_defaults(func=cmd_race)
    p = sub.add_parser("stint", help="B2 forecast of one stint as JSON (exit code 2: refused)")
    p.add_argument("--session-key", type=int, required=True)
    p.add_argument("--driver", type=int, required=True)
    p.add_argument("--from-lap", type=int, required=True, help="first lap of the stint (out-lap)")
    p.add_argument("--compound", required=True, help="SOFT, MEDIUM, HARD or a nominated C-code")
    p.add_argument("--tyre-age", type=int, default=0, help="tyre age at the start (default 0)")
    p.add_argument("--laps", type=int, help="stint laps (default: 15 or to the race end)")
    p.add_argument("--after-clean-laps", type=int,
                   help="in-stint forecast after this many clean stint laps (only 3; observed "
                   "origins only)")  # fmt: skip
    p.set_defaults(func=cmd_stint)
    p = sub.add_parser("instint", help="in-stint forecast comparison of one season")
    p.add_argument("--season", type=int, required=True)
    p.add_argument("--out", type=Path, help="output directory (default: reports/)")
    p.set_defaults(func=cmd_instint)
    args = parser.parse_args(argv)
    args.func(args)
