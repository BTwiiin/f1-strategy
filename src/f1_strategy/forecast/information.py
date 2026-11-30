"""Forecast-side view of the store (docs/forecasting.md, information set).

``AsOf`` exposes only checkpoint-gated reads: ``as_of(table, t)`` (records with
``available_at < t``), the fitted set of a T1 origin at ``t0``, and the ungated schedule
and reference tables. It holds no connection attribute, so forecast code cannot run
arbitrary queries.
"""

from datetime import UTC, datetime

import duckdb

from f1_strategy.data.access import UNGATED, Access


def _equals(column: str, value: object) -> duckdb.Expression:
    return duckdb.ColumnExpression(column) == duckdb.ConstantExpression(value)


class AsOf:
    __slots__ = ("_access",)

    def __init__(self, access: Access):
        self._access = access

    def as_of(
        self,
        table: str,
        t: datetime,
        session_key: int | None = None,
        driver_number: int | None = None,
    ) -> duckdb.DuckDBPyRelation:
        rel = self._access.as_of(table, t)
        if session_key is not None:
            rel = rel.filter(_equals("session_key", session_key))
        if driver_number is not None:
            rel = rel.filter(_equals("driver_number", driver_number))
        return rel

    def reference(self, table: str) -> duckdb.DuckDBPyRelation:
        """Ungated schedule or reference table (known before any race)."""
        if table not in UNGATED:
            raise ValueError(f"{table!r} is gated; use as_of")
        return self._access.as_of(table, datetime.max.replace(tzinfo=UTC))

    def fitted_set(
        self, session_key: int, driver_number: int, stint_number: int, t0: datetime
    ) -> dict | None:
        return self._access.fitted_set(session_key, driver_number, stint_number, t0)

    def race_start(self, session_key: int) -> datetime:
        return self._access.race_start(session_key)
