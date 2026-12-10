"""Paths and database access shared by the season run.

A development season (evaluation.toml [splits]) is read from ``dev.duckdb``; a holdout season
from ``holdout.duckdb``, which ``Access`` opens only at the freeze tag (data.toml [holdout])
with a clean tree. Both hold the earlier seasons that form the history.
"""

from f1_strategy import config
from f1_strategy.data.access import Access

REPO = config.CONFIG_DIR.parent
DB_DIR = REPO / config.load("data")["db_dir"]
REPORTS = REPO / config.load("data")["reports_dir"]


def _splits() -> dict:
    return config.load("evaluation")["splits"]


def dev_seasons() -> list[int]:
    s = _splits()
    return s["burn_in_seasons"] + s["development_seasons"]


def role(season: int) -> str:
    """``dev`` for a development season, ``holdout`` for a holdout season; burn-in seasons
    are history only and are never scored."""
    s = _splits()
    if season in s["development_seasons"]:
        return "dev"
    if season in s["holdout_seasons"]:
        return "holdout"
    raise ValueError(f"season {season} is neither a development nor a holdout season")


def access(season: int) -> Access:
    """Read access for a run that scores ``season``."""
    if role(season) == "dev":
        return Access("dev", DB_DIR, dev_seasons=dev_seasons())
    tag = config.load("data")["holdout"]["freeze_tag"]
    return Access("holdout", DB_DIR, dev_seasons=dev_seasons(), repo=REPO, freeze_tag=tag)
