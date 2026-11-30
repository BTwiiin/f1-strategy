"""Cutoff-gated, role-separated read access to the DuckDB store.

- ``dev`` opens only ``dev.duckdb``, which holds burn-in and development seasons only.
- ``holdout`` opens ``holdout.duckdb`` (all seasons) and only from the exact frozen commit.

``as_of(table, t)`` returns rows whose reconstructed availability (``available_at``, see
docs/scope.md) is strictly before ``t``. Schedule metadata (meetings, sessions) is not gated.
"""

import subprocess
from datetime import datetime
from pathlib import Path

import duckdb

from f1_strategy.data import canonical, sql

ROLES = ("dev", "holdout")
UNGATED = ("meetings", "sessions", *canonical.REFERENCE)
GATED = (
    "drivers",
    "laps",
    "stints",
    "pit",
    "race_control",
    "weather",
    "intervals",
    "position",
    "session_result",
    "starting_grid",
    *canonical.TABLES,
    *canonical.RETROSPECTIVE,
)
# Derived tables are stored under their own name; source records under ``stg_<name>``.
DERIVED = (*canonical.REFERENCE, *canonical.TABLES, *canonical.RETROSPECTIVE)


def relation(table: str) -> str:
    return table if table in DERIVED else f"stg_{table}"


class AccessError(PermissionError):
    pass


def db_path(db_dir: Path, role: str) -> Path:
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}")
    return db_dir / f"{role}.duckdb"


def _git(repo: Path, *args: str) -> str:
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if out.returncode != 0:
        raise AccessError(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout.strip()


def verify_frozen(repo: Path, tag: str) -> str:
    """Return the frozen commit if HEAD is exactly ``tag``'s commit with a clean tree."""
    try:
        tagged = _git(repo, "rev-list", "-n", "1", tag)
    except AccessError as e:
        raise AccessError(f"freeze tag {tag!r} does not exist") from e
    head = _git(repo, "rev-parse", "HEAD")
    if head != tagged:
        raise AccessError(f"HEAD {head[:12]} is not the frozen commit {tagged[:12]} ({tag})")
    # Untracked (non-ignored) files count too: frozen means exactly the tagged tree.
    if _git(repo, "status", "--porcelain"):
        raise AccessError("working tree has uncommitted or untracked changes")
    return head


class Access:
    def __init__(
        self,
        role: str,
        db_dir: Path,
        *,
        dev_seasons: list[int],
        repo: Path | None = None,
        freeze_tag: str | None = None,
    ):
        """Open the role's database read-only; the holdout role verifies the frozen commit."""
        self.role = role
        self.frozen_commit = None
        if role == "holdout":
            if repo is None or freeze_tag is None:
                raise AccessError("holdout access requires the repository and freeze tag")
            self.frozen_commit = verify_frozen(repo, freeze_tag)
        self.con = duckdb.connect(str(db_path(db_dir, role)), read_only=True)
        self.con.sql("SET TimeZone = 'UTC'")
        if role == "dev":
            rows = self.con.sql("SELECT DISTINCT year FROM stg_sessions").fetchall()
            extra = sorted({r[0] for r in rows} - set(dev_seasons))
            if extra:
                self.con.close()
                raise AccessError(f"dev database contains seasons {extra}")

    def tables(self) -> list[str]:
        names = {r[0] for r in self.con.sql("SELECT view_name FROM duckdb_views()").fetchall()}
        names |= {r[0] for r in self.con.sql("SELECT table_name FROM duckdb_tables()").fetchall()}
        return [t for t in UNGATED + GATED if relation(t) in names]

    def as_of(self, table: str, t: datetime) -> duckdb.DuckDBPyRelation:
        if t.tzinfo is None:
            raise ValueError("cutoff must be timezone-aware")
        if table in UNGATED:
            return self.con.sql(f"SELECT * FROM {relation(table)}")
        if table not in GATED:
            raise ValueError(f"unknown table {table!r}")
        # Interval ends not yet reached at t are unknown: masked until they become available.
        masked = {"stints": "lap_end", "stints_clean": "lap_end", "track_status": "end_at"}
        if table in masked:
            col = masked[table]
            return self.con.sql(
                f"SELECT * EXCLUDE (end_available_at) REPLACE ("
                f"CASE WHEN end_available_at < $t THEN {col} END AS {col}) "
                f"FROM {relation(table)} WHERE available_at < $t",
                params={"t": t},
            )
        if table == "laps_clean":
            return self.con.sql(sql.load("laps_as_of"), params={"t": t})
        return self.con.sql(
            f"SELECT * FROM {relation(table)} WHERE available_at < $t", params={"t": t}
        )

    def fitted_set(
        self, session_key: int, driver_number: int, stint_number: int, t0: datetime
    ) -> dict | None:
        """Compound, C-code, initial tyre age and start lap of a T1 origin's fitted stint,
        whose record becomes available at the out-lap start ``t0``. The strict ``as_of(t0)``
        rule hides it; docs/forecasting.md adds these fields to the information set at
        ``t0``. ``None`` when the stint is not known by ``t0``."""
        if t0.tzinfo is None:
            raise ValueError("t0 must be timezone-aware")
        params = {"s": session_key, "d": driver_number, "k": stint_number, "t": t0}
        rel = self.con.sql(sql.load("fitted_set"), params=params)
        rows = rel.fetchall()
        return dict(zip(rel.columns, rows[0], strict=True)) if rows else None

    def race_start(self, session_key: int) -> datetime:
        """Pre-race checkpoint of a race session."""
        row = self.con.sql(
            "SELECT date_start FROM stg_sessions WHERE session_key = $k", params={"k": session_key}
        ).fetchall()
        if not row:
            raise KeyError(session_key)
        return row[0][0]

    def close(self) -> None:
        self.con.close()
