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

After the 2024 strategy comparison, unused code, tests and config were removed: the M6 machinery, the synthetic gate checks, B2 + race, and the GBM with its features. The last commit containing them is e2195bb.

## Comparison rule (written before any real GAM or GBM result)

- **Data:** 2024, with the same walk-forward origins and common scored set as M5 (598 origins, 7,355 target laps). Every model forecasts every row.
- **Beating B2:** a model beats B2 if its paired MAE difference against B2 at h = 10 has a 90 % interval entirely below 0. The difference is `metrics.paired_mae_difference` with the `[metrics]` bootstrap settings: a race-cluster bootstrap.
- **Winner:** among models that beat B2, the one with the lowest h = 10 MAE. If none beats B2, B2 stays.
- **Also reported:** h = 5 and h = 15 are shown beside h = 10 but do not decide.

## 2025 holdout plan (written before any 2025 data is read)

- **When:** 2025 is opened once, after the strategy work (M7) is done.
- **Primary:** B2 on 2025, with B0 and B1 for context, using the same walk-forward and metrics as on 2024.
- **Secondary, declared now:** GAM against B2 on 2025, with the same rule as on 2024. The GAM beats B2 if its paired MAE difference at h = 10 has a 90 % interval entirely below 0.
- **Strategy, declared now:** the 2024 strategy comparison is run once on 2025 with the same rule, the same pit-loss margins (0.78 s circuit, 3.16 s global, from 2024 S10) and the same field check.
- **Pit loss, declared now:** the error of the D14 estimate on 2025, defined as in `reports/m5_baselines.md` S10, descriptive only.
- **Not carried:** the GBM is not run on 2025.
- **No additions:** this applies to everything above. No other model, rule or analysis is added after 2025 is opened.

## Strategy comparison on 2024 (written before any result)

- **Question:** for each 2024 dry race, is the best one-stop plan or the best two-stop plan faster for one car, according to B2 and the pit-loss estimate? By how much?
- **Inputs:** all are known before the race start.
  - B2, fitted on the race's history as in the walk-forward: compound offsets and linear wear per C-code. The common trend is shared by all plans and does not change the difference.
  - The D14 pit-loss estimate and its level (circuit or global).
  - The nominated compounds and the scheduled race laps.
  - The event rules in `config/events/`.
  - Every plan starts on a new set.
- **Plans:** all legal plans with 1 and 2 stops (`simulation/plans.py`).
  - A plan is excluded if any stint reaches a tyre age above the largest age of that C-code in the race's history.
  - A plan is also excluded if it uses a C-code with no B2 value.
  - Exclusions are counted and reported.
- **Difference:** Δ = time of the best two-stop plan minus time of the best one-stop plan (`simulation/simulator.py`). Δ > 0 favours one stop.
- **Tyre uncertainty:**
  - The history races are resampled by a race-cluster bootstrap, and B2 is refitted on each sample. A race drawn twice is relabelled as two distinct races.
  - The samples come from `config/evaluation.toml`: `parameter_bootstrap_samples` = 200 under `[intervals]`, and the seed `bootstrap_seed` = 0 under `[metrics]`.
  - Pit loss is held at its estimate in this bootstrap.
  - The plan set is fixed by the point fit. A sample in which any plan of that set has no value is dropped and counted.
  - The 90 % interval of Δ is the 5th to 95th percentile over samples. The best plan of each class is taken per sample.
- **Pit-loss margin:**
  - Within a stop class every plan has the same pit loss, so Δ is linear in it.
  - The break-even pit loss is the pit loss at which Δ = 0 at the point fit.
  - The margin is the S10 mean absolute error of the estimate's level: 0.78 s for circuit, 3.16 s for global.
- **Call per race:**
  - "One stop" if the 90 % interval of Δ is entirely above 0, and the pit-loss estimate is more than the margin away from break-even, on the one-stop side.
  - "Two stops" in the mirror case.
  - Otherwise "too close".
  - If no plan of one stop class remains after exclusions, the call is "no comparison", Δ and break-even are not reported, and the race is counted under that call in the summary.
- **Field check:** descriptive and confounded, with no threshold.
  - It covers only races with a green-flag lap share of at least 0.80, no red flag after lap 1 and no intermediate or wet tyre.
  - The field's stop count is the most common number of tyre-changing stops among classified finishers. A tie is reported as a tie.
  - Agreement is reported only for races with a clear call and a clear field mode.
  - This uses after-race data and never enters a forecast. It is not evidence that the model is right: teams choose stops, and safety cars change them.
- **Leakage:**
  - The strategy table for a race must be unchanged when records with `available_at` at or after the race start are rewritten. This is an L2-style scramble test with `tests/scramble.py`.
  - The existing L-tests stay and must pass.
- **Expectation, stated in advance:** the model is likely biased towards one stop.
  - The synthetic E1 check showed that tyre management biases B2 towards fewer stops (`docs/modelling_plan.md`).
  - B2's mean degradation-slope error on 2024 was −0.013 s/lap (90 % interval −0.032 to +0.006, `reports/m5_baselines.md`): in the direction of underestimation, but not distinguishable from zero.
  - The result is reported as it comes. The rule above does not change after results.
- **Output:** `reports/strategy_2024.md` and `.csv`, with one row per race and these columns:
  - race, laps, compounds, pit loss and level;
  - best one-stop plan id, best two-stop plan id;
  - Δ at the point fit with its 90 % interval, break-even pit loss, call;
  - excluded-plan count, dropped samples;
  - field mode, agreement.

  The summary gives the count of each call, and the agreement share over races with a clear call and a clear field mode.
- **Not used for M7:** the scenario grid, minimax regret, robust/fragile labels, feasibility gate, E3 placebo and Pirelli comparison described in `docs/evaluation.md`. They stay in the repository as history.
- **Scope:** 2024 only. 2025 stays sealed per the 2025 holdout plan above.

## In-stint forecast (written before any in-stint result)

- **How it differs from earlier work:**
  - B2 + race (D18) updates the race-level parameters at the stint start from all drivers' laps; it failed the comparison rule (−0.038 s, −0.076 to +0.001 at h = 10).
  - T2 (D6, D40) normalises a pre-race profile on a 3-lap anchor after the fact; it is descriptive, with an anchor noise floor of about 0.26 s.
  - The in-stint forecast is made at a checkpoint inside the stint and updates one number, the stint's level, from the stint's own laps known then.
- **Checkpoint:** t₃ is the first time 3 clean laps of the current stint are known through `AsOf`. The times searched are each in-stint lap's availability plus 1 µs; "clean" is the lap status in force at that time, deletions included. s₃ is the stint lap of the last clean in-stint lap known at t₃.
- **Population and targets:** the M5 origins (eligible origins in dry races) with a B2 forecast, s₃ ≤ 12 and at least one target. Targets are the stint's clean laps after s₃ up to stint lap 15, in the final classification. The common scored set is every target lap of these origins; every candidate forecasts every row.
- **Candidates:**
  - **B2** from the stint start, unchanged (the reference);
  - **naive in-stint:** the mean of the last 3 clean in-stint laps known at t₃, flat;
  - **B2 + level shift:** B2 plus w₃ times the mean B2 residual (observed − B2) of the clean in-stint laps known at t₃.
- **Weight:** w₃ = 0.3845 (504 origins); w₅ = 0.5463 (492 origins) for the descriptive k = 5. Each is fixed once from 2023 B2 walk-forward residuals, before any 2024 in-stint result: the OLS slope, with an intercept that is then dropped, of the mean B2 residual over an origin's targets on the mean B2 residual of its in-stint laps, one point per origin (`config/model.toml` `[instint]`, `season_instint.weight`). A weight outside [0, 1] would have stopped the work; the estimator does not change.
- **Rule:** B2 + level shift passes if its paired MAE difference against B2 **and** its paired MAE difference against naive in-stint each have a 90 % interval entirely below 0, over all targets of the common scored set (stint laps s₃ + 1 to 15). The difference is `metrics.paired_mae_difference` with the `[metrics]` bootstrap settings (race clusters).
- **Also reported, never deciding:** naive in-stint against B2; the unshrunk shift (w = 1); targets at stint laps ≤ 10; k = 5 with w₅; mean error by stint lap.
- **Data:** 2024 only. One verdict: no other k, weight, set or interval setting after the first result.
- **Adoption:** the stint tool adopts the in-stint forecast only if the rule passes on 2024 **and** on 2025 post-holdout check #1 below.

## Post-holdout checks on 2025

- The 2025 holdout was opened once, from `freeze-m7`. Any later run on 2025 is a **post-holdout check**, never a holdout result, and is labelled "post-holdout check #N".
- **Each check** is developed and decided on 2024 only, with its rule written here before its 2024 result. It then runs once on 2025 from its own tag, with `[holdout] freeze_tag` in `config/data.toml` set to that tag in the tagged commit. There is no rerun; a failure is reported as it comes.
- **Log** (every check, failures included):

| # | Check | Tag | 2024 verdict | 2025 result |
|---|---|---|---|---|
| 1 | In-stint forecast (rule above) | `post-holdout-1` | passes: shift − B2 −0.0963 s (−0.1300 to −0.0626), shift − naive −0.0826 s (−0.1260 to −0.0392); 5,594 laps, 577 origins, 21 races ([`reports/instint_2024.md`](../reports/instint_2024.md)) | post-holdout check #1: passes: shift − B2 −0.0685 s (−0.0957 to −0.0412), shift − naive −0.0868 s (−0.1105 to −0.0631); 5,278 laps, 555 origins, 21 races ([`reports/instint_2025.md`](../reports/instint_2025.md)) |
