"""SQL used by the data pipeline, kept in ``.sql`` files so that editors highlight it and it
can be run directly in the DuckDB CLI. Values are passed as DuckDB variables
(``getvariable('name')``) or prepared parameters (``$name``), never formatted into the text.
"""

from functools import cache
from pathlib import Path

import duckdb

_DIR = Path(__file__).parent


@cache
def load(name: str) -> str:
    """Text of ``<name>.sql`` in this package."""
    return (_DIR / f"{name}.sql").read_text(encoding="utf-8")


def run(con: duckdb.DuckDBPyConnection, name: str) -> None:
    """Execute every statement of ``<name>.sql``."""
    con.sql(load(name))


def set_variables(con: duckdb.DuckDBPyConnection, **values: object) -> None:
    for key, value in values.items():
        con.execute(f"SET VARIABLE {key} = ?", [value])
