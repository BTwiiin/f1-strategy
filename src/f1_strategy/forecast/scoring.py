"""Scoring-side (retrospective) tables. Nothing here is a forecast input."""

import numpy as np

from f1_strategy.data import sql
from f1_strategy.data.access import Access


def origin_frame(scoring: Access) -> dict[str, np.ndarray]:
    """Every T1 origin with its key and ``t0`` (``forecast_origin_frame.sql``). Object
    arrays, so ``t0`` stays a timezone-aware datetime."""
    rel = scoring.con.sql(sql.load("forecast_origin_frame"))
    cols = list(zip(*rel.fetchall(), strict=True))
    return {c: np.array(v, dtype=object) for c, v in zip(rel.columns, cols, strict=True)}
