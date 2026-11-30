"""Figure style and result files for the M4 notebooks.

Each notebook writes its key numbers to ``notebooks/results/<name>.json`` (compared across
clean-kernel runs for reproducibility and cited by docs/modelling_plan.md) and its figures to
``notebooks/figures/``.
"""

import json
from pathlib import Path

import numpy as np

from f1_strategy import config

NOTEBOOKS = config.CONFIG_DIR.parent / "notebooks"
# Categorical slots in fixed order (validated default palette); compounds C1..C5 use 1..5.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
COMPOUND_COLOR = dict(zip(("C1", "C2", "C3", "C4", "C5"), SERIES, strict=False))
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 130,
            "savefig.bbox": "tight",
            "font.size": 9,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "axes.titlesize": 10,
            "axes.titlelocation": "left",
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "lines.linewidth": 2.0,
            "lines.markersize": 5,
            "legend.frameon": False,
            "axes.prop_cycle": mpl.cycler(color=SERIES),
        }
    )


def savefig(fig, name: str) -> Path:
    path = NOTEBOOKS / "figures" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Software": None})
    return path


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 6)
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    return x


def save_result(name: str, result: dict) -> Path:
    path = NOTEBOOKS / "results" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_plain(result), indent=1, sort_keys=True) + "\n")
    return path
