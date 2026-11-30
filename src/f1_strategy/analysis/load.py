"""Read-only extraction of development data for the M4 notebooks.

All reads go through ``Access("dev")``; the retrospective ``laps_final`` view and the
``eda_stints`` table are temporary objects of that read-only connection.
"""

from pathlib import Path

import numpy as np

from f1_strategy import config
from f1_strategy.data import canonical, sql
from f1_strategy.data.access import Access

DB_DIR = config.CONFIG_DIR.parent / config.load("data")["db_dir"]


def open_dev(db_dir: Path = DB_DIR) -> Access:
    """Development access with the retrospective views used by the analysis."""
    splits = config.load("evaluation")["splits"]
    acc = Access(
        "dev", db_dir, dev_seasons=splits["burn_in_seasons"] + splits["development_seasons"]
    )
    sql.run(acc.con, "laps_final")
    canonical.create_result_status(acc.con)
    sql.run(acc.con, "stint_ends")
    sql.run(acc.con, "eda_stints")
    return acc


def fetch(acc: Access, query: str, **params: object) -> dict[str, np.ndarray]:
    """Column arrays of a query (an ``.sql`` name or inline text)."""
    text = sql.load(query) if query.isidentifier() else query
    return acc.con.sql(text, params=params or None).fetchnumpy()


def race_laps(acc: Access) -> dict[str, np.ndarray]:
    return fetch(acc, "eda_race_laps")


def stints(acc: Access) -> dict[str, np.ndarray]:
    return fetch(acc, "SELECT * FROM eda_stints ORDER BY session_key, driver_number, stint_number")


def subset(cols: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[mask] for k, v in cols.items()}
