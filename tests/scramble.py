"""Helper for L2 (forecasts unchanged when future records change): a copy of a database
with every record known from ``t`` on rewritten."""

import shutil
from datetime import datetime
from pathlib import Path

import duckdb

SQL = Path(__file__).parent / "sql" / "scramble_after.sql"


def scrambled_copy(db_file: Path, out_dir: Path, t: datetime) -> Path:
    """``<out_dir>/dev.duckdb``: ``db_file`` with tests/sql/scramble_after.sql applied at ``t``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "dev.duckdb"
    shutil.copyfile(db_file, out)
    con = duckdb.connect(str(out))
    try:
        con.sql("SET TimeZone = 'UTC'")
        con.execute("SET VARIABLE t = ?::TIMESTAMPTZ", [t])
        con.sql(SQL.read_text())
    finally:
        con.close()
    return out
