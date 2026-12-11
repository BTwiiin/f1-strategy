"""Figure for the README: B2 stint forecasts against the actual laps of race 9617.

    uv run python scripts/plot_race.py

Reads only ``reports/race_9617.csv`` and writes ``reports/race_9617.png``. Stints are chosen by
a fixed rule: among origins with at least 10 target laps, the lowest, the median (lower middle
for an even count) and the highest B2 MAE at stint laps <= 10; ties go to the lowest driver
number. The PNG carries no software metadata, so reruns give identical bytes.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

REPORTS = Path(__file__).resolve().parent.parent / "reports"
SRC, OUT = REPORTS / "race_9617.csv", REPORTS / "race_9617.png"
MIN_LAPS, H = 10, 10


def stints() -> list[dict]:
    by: dict[tuple[int, int], list[dict]] = {}
    with SRC.open() as f:
        for r in csv.DictReader(f):
            by.setdefault((int(r["driver_number"]), int(r["stint_number"])), []).append(r)
    out = []
    for (d, k), rs in by.items():
        if len(rs) < MIN_LAPS:
            continue
        e = [abs(float(r["error"])) for r in rs if int(r["stint_lap"]) <= H]
        out.append({"driver": d, "stint": k, "compound": rs[0]["compound_code"],
                    "start": int(rs[0]["lap_start"]), "mae": sum(e) / len(e),
                    "x": [int(r["stint_lap"]) for r in rs],
                    "obs": [float(r["observed"]) for r in rs],
                    "b2": [float(r["b2"]) for r in rs]})  # fmt: skip
    return sorted(out, key=lambda s: (s["mae"], s["driver"]))


def main() -> None:
    ranked = stints()
    picks = [ranked[0], ranked[(len(ranked) - 1) // 2], ranked[-1]]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=False)
    for ax, s, label in zip(axes, picks, ("lowest", "median", "highest"), strict=True):
        ax.plot(s["x"], s["b2"], color="tab:blue", label="B2 forecast")
        ax.plot(s["x"], s["obs"], "o", color="black", markersize=4, label="actual lap")
        ax.set_title(f"Driver {s['driver']}, {s['compound']}, start lap {s['start']}\n"
                     f"MAE (stint laps ≤ {H}) {s['mae']:.3f} s ({label})", fontsize=9)  # fmt: skip
        ax.set_xlabel("stint lap")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("lap time (s)")
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("United States GP 2024 (session 9617): B2 forecast from the stint start",
                 fontsize=10)  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT, dpi=110, metadata={"Software": None})
    print(f"{len(ranked)} stints with >= {MIN_LAPS} target laps; wrote {OUT.name}")


if __name__ == "__main__":
    main()
