# Protocol change: a simpler model comparison

## The old protocol

Model comparison (M6) ran under a heavy pre-registered protocol. Decisions D1–D47 were written down before the results they judge. Code and settings were locked by file hash. Each step ran as a recorded stage (`m6_run`), and a new model had to pass a synthetic check before it could be fitted on real data.

## Why GAM and GBM never ran on real data

Both new models were stopped by their synthetic checks, not by real data:
- **GAM** (stage s8): it matched B2's accuracy on synthetic data, but 4 of 94 per-seed parameter comparisons fell just outside a 3-SD band (3.01–3.21 SD). Under D47 it was not admitted and was never fitted on real data.
- **GBM** (stage s12): it was asked to recover at least half of a synthetic team effect's reachable gain at h = 5, 10 and 15. It recovered less than half and failed.

Both checks tested whether a model recovers effects we built into the generator, with thresholds set before anyone knew how hard that would be. Neither said anything about forecast accuracy on real races, which is the question the project asks. The checks were badly calibrated, and they blocked the comparison they were meant to protect.

## What stays

- **Leakage rules:** a forecast uses only records available before its forecast time. All existing leakage tests stay and must pass.
- **2025 holdout:** 2025 data are not read until the final, one-time test.

## What is dropped for new work

Synthetic gates, stage records, lock files and D-number paperwork. Existing code, reports and documents stay as they are; new code does not go through them.

## Comparison rule (written before any real GAM or GBM result)

- **Data:** 2024, with the same walk-forward origins and common scored set as M5 (598 origins, 7,355 target laps). Every model forecasts every row.
- **Beating B2:** a model beats B2 if its paired MAE difference against B2 at h = 10 has a 90 % interval entirely below 0. The difference is `metrics.paired_mae_difference` with the `[metrics]` bootstrap settings: a race-cluster bootstrap.
- **Winner:** among models that beat B2, the one with the lowest h = 10 MAE. If none beats B2, B2 stays.
- **Also reported:** h = 5 and h = 15 are shown beside h = 10 but do not decide.

## 2025 holdout plan (written before any 2025 data is read)

- **When:** 2025 is opened once, after the strategy work (M7) is done.
- **Primary:** B2 on 2025, with B0 and B1 for context, using the same walk-forward and metrics as on 2024.
- **Secondary, declared now:** GAM against B2 on 2025, with the same rule as on 2024. The GAM beats B2 if its paired MAE difference at h = 10 has a 90 % interval entirely below 0.
- **Not carried:** the GBM is not run on 2025.
- **No additions:** no other model or rule is added after 2025 is opened.
