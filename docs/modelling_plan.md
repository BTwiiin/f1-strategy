# Modelling plan

This document fixes the definitions deferred to M4 ([`evaluation.md`](evaluation.md#open-definitions)) and resolves or accepts each M3 limitation ([`data_quality.md`](data_quality.md#limitations-carried-into-m4)). It is committed before any model-comparison result. [M5 decisions](#m5-decisions) (D14–D20) are pre-registered before M5 computes any real forecast error, pit loss or `g`. Values are in `config/model.toml` and `config/evaluation.toml`; every value set here is provisional until the M7 freeze.

Evidence comes from the exploratory notebooks `notebooks/N1`–`N7`. Their key numbers are in `notebooks/results/N*.json`, cited below as `N3:D3.g` (file : key). The notebooks read development data only through `Access("dev")`. They are retrospective and in-sample: none of them computes a forecast or compares models.

## Data exposure and provenance

The analysis looked at lap-time outcomes from both 2023 and 2024. **2024 is therefore partly exposed development data, not an untouched validation set.** It remains the season that selects models, but its results are optimistic to the extent that M4 decisions fit 2024. The only untouched test is the 2025 holdout.

Each decision carries a provenance tag:

| Tag | Meaning |
|---|---|
| structural | set without outcome data |
| 2023-outcome | derived from 2023 lap times by a rule declared in the notebook before it ran; 2024 shown only as a check |
| 2024-coverage | uses 2024 counts or availability, not lap times |
| 2024-outcome | informed by 2024 lap times |

Decisions are provisional until the experiments that use them (M5, M6) are complete. A decision may change only before the result that depends on it has been computed, and the change is recorded here.

## Decisions

### D1 Reference tyre age: 6 (2023-outcome)
- **Rule** (N2): take stints k ≥ 2 on new sets and measure the excess of stint laps 2–5 over each stint's own linear trend on stint laps 6–15. The reference age is the first lap from which both the median and the 10 % trimmed mean of the excess stay within ±0.05 s.
- **2023 result:** the excess at laps 3–5 is +0.11 / +0.05 / +0.05 s, giving 6. Alternative fit windows give 6 or 7 (`N2:D1_sensitivity`).
- **2024 check:** gives 3 (3–5 across windows). The early-stint shape is therefore not stable between seasons.
- **Consequences are small:**
  - `A_max` is identical for reference ages 3 and 6 for every compound (`N1:a_max_pooled`).
  - With linear `f_c`, B2's predictions do not depend on the reference age; it only re-expresses `δ_c`.
- **Stint lap 2 on new sets** is a fresh-tyre peak (2024: −0.09 s; SOFT: −0.5 to −0.7 s). By user decision there is no lap-2 term. Laps below the reference age stay in training and remain T1 targets.
- Contiguity of support is measured from the reference age.

### D2 B2 form and training sample (2023-outcome)
- B2 stays exactly as in [`scope.md`](scope.md#pace-model).
- **Training rule:** race laps 1–5 are excluded from training (`first_training_race_lap = 6`).
- **Evidence (stint 1, measured against its later trend):** race laps 2–5 are +0.99 / +0.31 / +0.11 / +0.09 s slow in 2023. The D1 tolerance rule gives lap 6 in both seasons (`N2:D2_rule_first_race_lap`).
- The median per-race `g` barely moves: 0.0565 / 0.0559 / 0.0556 s/lap in 2023 for a first training lap of 2 / 5 / 6.
- The rule lives here only, not in `scope.md`.

### D3 Shrinkage (2024-coverage, 2023–2024-outcome)
- **Estimator:** pooled method-of-moments empirical Bayes. Over circuits with two editions:
  - τ² (between-circuit variance) = the covariance of the two editions;
  - σ²_edition = (variance of the centred difference − mean sampling variance) / 2.
- **Circuit weight** for `n` past editions: `w = τ² / (τ² + (σ²_edition + s̄²)/n)`.
- **Gate:**
  - The gate counts edition pairs **pooled over circuits** in the training window, never per circuit.
  - A parameter receives circuit weight only if the 5 % circuit-bootstrap quantile of τ² is above zero.
- **Evidence** (`N3:D3`):
  - 13 circuits have a fitted dry race in both seasons.
  - For `g`: τ² = 1.9·10⁻⁴ and σ²_edition = 0.9·10⁻⁴. The weight for one past edition is 0.44 (90 % interval 0.08–0.65). The estimate is stable only when all 13 pairs are used.
  - Degradation slopes: stable for C3, not for C2 or C4.
  - A 2024 walk-forward window holds 0–12 pairs, and 10 or more only in the last three races (`N3:pairs_available_per_2024_window`).
- **Decision:** B2 uses **complete pooling** (circuit and season weights 0) in development and in the frozen procedure.
  - Circuit and season effects computed with this estimator, gated at 10 or more pooled pairs, form feature group F2. They are kept only under D9.
  - Reason: the development walk-forward cannot exercise a circuit level, and a component that development cannot validate does not enter the frozen holdout procedure.

### D4 Loss (structural; supported by N4)
- B2 uses a Huber loss with `k = 1.345` × the MAD-based residual SD. The GBM objective is Huber as well.
- **Evidence:**
  - residuals have a robust SD of 0.39 s against a plain SD of 0.61–0.65 s;
  - excess kurtosis is 9–30;
  - 13 % of residuals lie beyond 1.96 robust SDs, and three quarters of those are slow laps (`N4:tails`).
- **Implementation note (M6, convergence fallback):** the B2 history fit iterates Huber IRLS with the scale re-estimated every iteration, up to 100 iterations. Only if that iteration has not converged by then (slow convergence or a cycle), the scale is frozen at its value in iteration 100 and IRLS continues with that fixed scale to the same tolerance. With a fixed scale the problem is convex and the iteration cannot cycle. A cap of 10,000 further iterations raises an error, as before. The estimate is the Huber M-estimate with this loss and k at the frozen MAD-based scale; the reported scale stays the MAD-based SD of the final residuals, and an iteration count above 100 marks the fallback. Every fit that converges within 100 iterations is unchanged. No real 2024 B2 history fit used the fallback: all converged within 100 iterations (at most 28 in `b2_fits_2024.json`).

### D5 Intervals (structural)
- **Predictive intervals:** split conformal by horizon.
  - The unit is the origin.
  - Calibration uses the out-of-sample walk-forward errors of origins in the 10 most recent races before the target race, with at least 5 such races. 2023 races serve as calibration sources once enough history exists.
  - Loss: pinball at 0.05 / 0.25 / 0.75 / 0.95.
- **Coverage is an empirical calibration objective, not a guarantee.** Races are not exchangeable, and residuals are serially correlated (lag 1: 0.40–0.46, `N4:acf_lags_1_5`). Realised coverage is reported by horizon, compound and race.
- **Strategy-parameter uncertainty:** race-cluster bootstrap, B = 200.

### D6 T2 normalisation (structural)
- **Anchor:** the first 3 clean laps of the stint with stint lap ≥ 6 (D1) and race lap ≥ 6 (D2). The predicted profile is normalised over the same laps. Anchor laps are not scored.
- **What T2 measures:** a **retrospective, anchor-conditioned profile shape** that uses observed laps of the stint. It is not a pre-race absolute forecast, and no claim of pre-race absolute accuracy is made from it.
- **Reporting:** results are reported with the anchor noise floor. The 3-lap anchor alone contributes about 0.26 s MAE for k ≥ 2 and 0.23 s for stint 1 (`N4:T2_anchor_floor`). Stint 1 is reported separately.

### D7 GAM specification (structural; N2, N7)
- **Form:** B2 plus a per-compound cubic P-spline in tyre age (10 knots, zero at the reference age) and a smooth race-lap trend `s(l)` (10 knots).
- **Smoothing:** each penalty is chosen by GCV over λ ∈ {0.1, 1, 10, 100, 1000}.
- **Why `s(l)`:** residuals of the linear-trend form are not flat over the race. The last tenth runs +0.15 to +0.21 s above the mean (`N2:residual_by_phase`).
- **No tyre-age × race-phase interaction** (D10).
- The shape of `s(l)` is model-implied. Strategy outputs still refit tyre parameters on the fixed common-trend grid.

### D8 GBM specification (structural)
- LightGBM fitted to race-cross-fitted out-of-fold B2 residuals.
- **Features:** the feature groups admitted under D9.
- **Fixed hyperparameters:**
  - 7 leaves, at least 200 rows per leaf, learning rate 0.05;
  - at most 2,000 trees, with early stopping (100 rounds) on the last 20 % of training-window races.
- **Fallback:** to B2 outside support (`A_max` of the training window).

### D9 Keep rule for feature groups and model rungs (structural; floor 2024-outcome)

A feature group, the D12 increment, or a higher rung is kept only if all of the following hold on 2024 walk-forward targets:
- **Practical gain:** the MAE gain at h = 10 is at least max(0.01 s, 10 % × (B2 MAE − 0.43 s)), where 0.43 s is the in-sample T1 floor at h = 10 (`N4:T1_insample_floor_mae_2024`).
- **Stability:** the gain has the same sign in both halves of 2024 and in at least 60 % of races.
- **Uncertainty:** the race-cluster 90 % interval of the gain excludes 0.
- **Non-inferiority at h = 5 and h = 15:** the upper 90 % bound of the MAE deterioration is ≤ Δ_NI.
  - Δ_NI = 0.01 s is a provisional practical margin, not zero deterioration.
  - For reference, the race-cluster SD of a single MAE is 0.024 s (`N4:mae_cluster_sd_h10`). Paired differences are more precise, and Δ_NI is re-checked on the first real model pair in M5, before any group decision.
- **Ties** go to fewer features.

Signal sizes from N5 and N6 are context only. They do not decide anything:
- traffic is +0.30 s at gaps under 0.5 s and about 0 beyond 2 s;
- within-race track temperature is about 0.004 s/°C over a range of about 4 °C;
- team-level slope deviations explain under 1 % of slope variance;
- practice long-run slopes rank with race slopes at ρ ≈ 0.2;
- the qualifying gap ranks with race pace level at ρ 0.68–0.80.

### D10 Stint-order phase term: not carried into M6 (2024-coverage, synthetic)
- **Phase overlap** (H6, `N1:phase_overlap`): no compound passes in at least 2 race thirds at every age band of its 2023 supported run. The counts are C1 4/6, C2 7/9, C3 8/10 and C4 6/8 bands; C5 is unsupported. High ages cannot occur early in a race.
- **E1 false-positive rate** (binding H7, `N7:scenarios`):
  - 4.8 % with correct noise and trend;
  - 6.7 % under phase-dependent censoring;
  - **11.2 % under tyre management** and **47 % under management, censoring and curvature combined**;
  - 63 % when the trend curvature is assumed wrongly.
- **Decision:** H7 fails, so steps 3–4 of [`stint_order.md`](stint_order.md#assessment) are not run. Stint-order invariance remains a documented limitation.

### D11 T1 population (structural)
- **Primary:** eligible origins in all dry races. **Secondary:** strategy-eligible races.
- **Origins:** a stint that the driver's next stint supersedes on the same out-lap (the empty stint a shifted boundary leaves after a red-flag tyre change) is not an origin. Eligible dry-race origins are therefore 650 (2023) and 653 (2024, after the restart-lap erratum), against 653 and 654 in M3's coverage report ([erratum](data_quality.md#erratum-superseded-empty-stints)); after the tyre-passage erratum ([erratum](data_quality.md#erratum-pit-passages-without-a-tyre-change)) 630 and 613 T1 origins, against 633 and 613 in M3's count, which still includes the three superseded Melbourne 2023 stints.
- Training never filters on the current race's retrospective eligibility.

### D12 Current-race information (structural; 2024-coverage)
- **B2 rung:** δ_c, d_c and g are estimated from history only. The driver-race intercept comes from the driver's own laps before t0.
- **B2 + race:** these parameters are additionally updated with clean laps of **all** drivers in the current race that are known at t0. The update is a precision-weighted combination of the historical and current-race estimates, with the race-level variance from a driver-block bootstrap. This uses only the information set of [`forecasting.md`](forecasting.md#t1-next-stint-forecast-primary).
- **Reporting:**
  - The increment is reported separately from architecture changes and kept only under D9.
  - The B2 rung without current-race pooling stays in every comparison.
  - B1 is unchanged.
- **Evidence** (`N3:H9`):
  - 71 % of dry-race origins have at least 3 other drivers and 30 clean laps on the fitted compound before t0 (median 82 laps); 11 % have none.
- **Limitations:**
  - 56 % of those laps come from drivers who already pitted onto the compound. They are selected by strategy choice and are never treated as a natural experiment.
  - Counts use as-of-t0 classification.
- **Leakage test (M5):** the update must not change when records with `available_at ≥ t0`, or retrospective race properties, are added.

### D13 Late-race origins (structural)
- **Flag:** laps remaining at stint start = scheduled `race_laps` − start lap + 1, using the scheduled distance only, never the completed one. An origin is flagged when this is ≤ 15 (`max_stint_lap`), i.e. its horizon reaches the flag.
- Flagged origins are reported separately. **There is no training exclusion.**
- **Evidence:** 2023 has 10 stints with clean laps and 10 or fewer laps remaining, and their effects flip sign between seasons (`N2:late_race`). A threshold derived from outcomes is therefore not estimable.
  - Excluding late stints leaves `g` unchanged in 2023: median 0.0561 against 0.0559 (`N2:g_median_excluding_late_stints`).
- **Non-stationarity risk:** the fastest-lap point, awarded in 2023–2024 and discontinued from 2025, changes late-race incentives in the holdout.

### Prior for unsupported compounds (structural)
- **With current-race data:** if laps on compound `c` known at t0 exist in the current race, use them as in D12.
- **Otherwise:** δ_c (and d_c) = the training-window mean over races, for the same relative label (HARD/MEDIUM/SOFT), at events whose nomination includes a C-code adjacent to `c`. The forecast is flagged *unsupported*.
- Substitutes are supported C-codes other than `c`. B1 and B2 use this history branch; the current-race branch belongs to B2 + race (D18).
- **Evidence:** C5 was nominated but unsupported at 2 of the 24 2024 training windows (`N1:nominated_unsupported`).

### Further findings that shape M5
- **H2, `tyre_age_at_start` is reliable:** used minus new sets at the same recorded age gives −0.035 s (90 % interval −0.064 to +0.001), within ±0.1 s (`N6:H2`). F1 uses it as recorded.
- **H8, censoring:**
  - Short stints ended by a green-flag stop are steeper than long ones (net slope 0.071 against 0.021 s/lap). That contrast is larger than for final stints ending at the flag (0.033 against 0.003) (`N5:H8_censoring`).
  - Endogenous selection is not ruled out, so the M5 censoring diagnostic compares origins that reached `h` with those that did not, by stint end type.
- **Post-stop level:** the residual drops by 0.11 s across stops in 2024 (90 % interval −0.16 to −0.06; 2023: −0.00, −0.10 to +0.13) (`N2:post_stop_residual_jump`). This is a level change that B2's shared intercept misses; it is tracked by the post-stop metric and is a target for F1 and the GAM age term.

## M5 decisions

Pre-registered before any real forecast error, pit-loss number or `g` value is computed. They fill definitions left open by the contract or make D9 and D12 operational; none of D1–D13 changes. All are structural. Values are in config.

**Lock rule.** Once the first real 2024 forecast errors are computed, every setting that a D9 verdict depends on is frozen: D9 itself, D17, D18 and D19. They may not change after B0, B1 or B2 numbers have been seen. The first real 2024 forecast errors were computed on commit `a238588`; D9, D17, D18 and D19 are frozen from that commit. The first B2 + race errors were computed on commit `045d6e4`, whose model code is that of `9dff4df` (only the runner differs); D18 and its implementation note are frozen from `045d6e4`. The first real pit-loss numbers were computed on commit `d0f88d5`; D14 and its implementation note are frozen from that commit. After the restart-lap erratum (Open items after M5), S7–S10 were recomputed on commit `2e55973`, with every locked setting unchanged. After the tyre-passage erratum they were recomputed on commit `94f896a`, again with every locked setting unchanged.

**Scope.** M5 reports metrics with coverage and the censoring diagnostic, and runs the Δ_NI re-check. All keep-or-drop verdicts (B1 against B0, B2 against B1, the D12 increment, feature groups) are taken in M6 under D9. M5 fits no feature-group model; the origin table carries the F1 inputs (new or used set, initial tyre age) as columns only.

### D14 Green-flag pit loss
- **Usable stop:** a tyre change in a dry past race, outside any neutralised window or red flag, with both pit laps timed and neither under unknown or double-yellow status. Stops without an availability time are never usable.
- **Loss of one stop:** (in-lap − mean of the clean laps 1–3 laps before it) + (out-lap − mean of the clean laps 1–3 laps after it). Each side needs at least 2 clean reference laps, taken from the same stint as the pit lap they stand in for. This is the incremental time over a normal in-lap and out-lap on the same tyres ([`scope.md`](scope.md#pace-model)).
- **Estimate for a race:** the median over usable stops at the same circuit in earlier races; with no earlier edition, the median over all earlier usable stops, labelled *global*. The target race's own stops are never used.
- **Pit-loss error** ([`evaluation.md`](evaluation.md#metrics-and-baselines)): estimate minus the median of the race's own usable stops, for races with at least 5 usable stops; other races are reported as not scored. Errors are reported separately for circuit and global estimates.
- **Global fallback is flagged *unsupported*:** when the estimate is the global median (no usable stop at the circuit in earlier races, in practice no earlier edition), the value is flagged *unsupported* in every output that uses it, as forecasts from the prior for unsupported compounds are. In the parameter interface it carries `fallback_level["pit_loss"] = "global"` (`parameters.py`). The flag is on the value; it does not change the plan support labels of [`evaluation.md`](evaluation.md#data-support), which feed the feasibility gate fixed at M0.
- **Rationale:** no model and no `g` enter, so the estimate is the same at every point of the common-trend grid. The trend cancels to first order; the remaining bias, of order 2 × (old minus new tyre slope), is about ±0.1 s. The median guards against stops with penalties or slow service, which are not filtered.
- **Implementation note** (fixed after the first real B0–B2 and B2 + race errors, before any real pit-loss number):
  - **Reference window:** "1–3 laps before/after" is fixed: laps in_lap − 1…−3 and out_lap + 1…+3 that are clean and in the stint of the pit lap they stand in for. A lap outside the window never replaces a missing one.
  - **Earlier races:** all earlier dry races, 2023 and 2024 alike, as in B2's history (as of the target race's start). The global median pools all of them.
  - **Unusable stops:** a stop is unusable if it has fewer than 2 clean laps in either window, for example a short stint or an immediate second stop.
  - **Scored season:** only 2024 is scored; 2023 is history.
  - **Naive comparison (descriptive):** for the same scored races, the report also gives the error of a naive estimate, the global median of all earlier usable stops for every race, per race and in summary, beside the D14 estimate. It shows how much the same-circuit history adds and decides nothing.
- **Synthetic recovery check** (`synthetic/pit_loss_recovery.py`, `tests/test_pit_loss.py`; criteria in `config/model.toml`, `[pit_loss_check]`, approved before the run): passed.
  - **(a) Without noise,** every usable stop's loss equals the true pit loss (21 s) plus its analytic tyre and trend terms K_in (d_old − G) − K_out (d_new − G), where K_in and K_out are the mean offsets of the reference laps used. 1,351 of 1,473 generated stops are usable; the largest deviation is 4·10⁻¹⁴ s (tolerance 10⁻⁹ s).
  - **(b) With noise** (E1 design, 0.39 s, 20 seeds, races 21–41), the mean error of the global median estimate is −0.005 s (limit ±0.15 s).
  - **Recorded, not asserted:** the SD of that error over races and seeds is 0.022 s, and the per-stop loss SD is 0.64 s.
  - The generator's races are distinct circuits, so every estimate there is global; the circuit path is tested on constructed data. The generator has no penalties, slow stops or traffic, so this check bounds the estimator's own bias, not the real spread.

### D15 Baseline B1
- B0 is the mean of the driver's last 3 clean laps known at t0 ([`forecasting.md`](forecasting.md#model-ladder)).
- **Lookup:** `m(c, a)` = the C-code × tyre-age cell coefficients of a two-way fixed-effects least-squares fit with driver-race effects, on the B2 training sample (D16). Global, never by circuit (consistent with D3). A cell is used only with at least 10 stints and 3 races in the training window (`[b1]`, fixed before any real B1 forecast); every other age takes the value of the nearest used age on that C-code (ties: the younger age), so ages beyond the oldest used age are capped at it.
- **Forecast at stint lap j:** B0 + m(c_new, a_j) − mean of m over the B0 laps, each B0 lap at its own C-code and tyre age.
- **No race-lap term:** the compound × age table absorbs the average common trend. This is a property of B1, not a defect to fix, and the table therefore never feeds the strategy layer.
- No current-race update. An unsupported C-code uses the prior for unsupported compounds.
- **Interpretation notes** (no change to the design):
  - B1 is fitted by least squares and B2 by Huber loss (D4), so part of any B1/B2 difference may come from the loss, not the structure.
  - Capping at the oldest used age makes B1 assume no further degradation beyond it. Before any forecast, this concerned about 1.6 % of the forecast laps at stint laps 2–15 of eligible 2024 origins (144 of 9,156). The first real 2024 evaluation run reports B1's error on capped laps descriptively.

### D16 B2 training sample and driver level
- **Training:** clean laps of earlier dry races (dryness from `race_eligibility`, available before the target race starts) at race lap ≥ 6 (D2); the current race never enters (D11). Complete pooling (D3). Refitted once per race at its start; every origin of the race uses that fit.
- **Supported C-codes only:** the fit uses only laps on C-codes supported in that training window, with support counted on the same history ([`evaluation.md`](evaluation.md#data-support)). B1 uses the same sample (D15).
  - Unsupported C-codes take the prior for unsupported compounds, so their laps would only add parameters that no forecast uses.
  - Reason: robustness, above all for the holdout, where new or rare compounds appear. In development, a single C5 lap at one tyre age made δ_C5 and d_C5 collinear, so the B2 history fit was rank-deficient and B2 had no forecast in four 2023 races (9078, 9094, 9102, 9110).
  - Adopted before any real forecast error was computed.
- **Driver level μ̂:** Huber location of the partial residuals (lap time minus the compound, age and trend terms) over the driver's clean laps known at t0 at race lap ≥ 6. Laps on a C-code unsupported in the window are valued with the prior, the same values the forecast uses, never with fitted values; they are never skipped, and with no value μ̂ is missing.
- **Fallback:** with fewer than 3 such laps, all clean laps known at t0 are used and the origin is flagged `mu_fallback`. Race laps 2–5 are slow (D2), so these forecasts are expected to be slow; they are reported separately.
- **Forecast at stint lap j:** μ̂ + δ_c + d_c (a_j − 6) − g · l_j, with a_j = initial age + j and l_j = start lap + j − 1.

### D17 Metrics and populations
- **Headline population:** D11 primary (dry races), including late-race origins (D13); the flagged and unflagged split and the strategy-eligible subset are reported alongside.
- **One common scored set:** the targets scored by every rung. Every headline number and every D9 input uses it; a rung added later must not shrink it.
- **MAE and RMSE:** pooled over target laps at stint laps ≤ h, as the N4 floor in D9. Coverage as defined in M3.
- **Secondary, origin-weighted MAE:** the mean of per-origin MAEs (each over the origin's targets at stint laps ≤ h), by horizon, so that long stints do not dominate. Reported beside the pooled MAE on the same common scored set. It never enters D9 or any verdict.
- **Post-stop level error:** predicted minus observed mean of the first 3 clean targets at stint laps ≤ 6 (at least 2), so the level is measured at the start of the stint.
- **Degradation error:** predicted minus observed OLS slope over stint lap, on the same targets (at least 5 clean targets spanning at least 5 stint laps). Both are net slopes, including the common trend, so a model with the true degradation and the true `g` has zero error.
- **Censoring diagnostic (H8):** origins that reached h against those that did not, by stint end type, at stint laps ≤ h and in the common window ≤ 5. Descriptive.
- **End types:** green-flag stop, neutralised stop, red-flag stop, chequered flag, retirement (DNF, DNS or DSQ). Origins whose stint ends in retirement stay in the headline population (D11) and are reported as their own row in every breakdown by end type. Scoring refuses a dry race whose result status is incomplete (data check 14), so finishers are never classified as retirements by default.
- **Uncertainty:** race-cluster bootstrap with a fixed seed; with about 20 races the intervals are approximate and reported as such.
- `mu_fallback` origins are reported separately (D16).

### D18 Current-race update (B2 + race; makes D12 operational)
- The current race is fitted with the B2 form on all drivers' clean laps known at t0 at race lap ≥ 6.
- A parameter is updated only if its current-race design is full rank, at least 3 drivers contribute, and the between-race variance τ² comes from at least 10 per-race estimates in the training window. If τ² is zero, there is no update.
- The current-race covariance comes from a driver-block bootstrap; the historical covariance is diag(τ²). The two are combined by multivariate precision weighting, then μ̂ is re-estimated.
- Built in M5 together with the D12 leakage test; its D9 verdict is taken in M6.
- **Implementation note** (D18 leaves these open; fixed after the first real B0–B2 errors and before any B2 + race error; settings in `[race_update]`):
  - **Parameters:** δ is updated as differences between the C-codes in the current-race fit, anchored at the history δ of the lowest of them, so δ_c = δ_hist(anchor) + updated contrast. d_c and g are updated directly. History values are those of B2 in that race, with the prior for unsupported compounds.
  - **τ²:** method of moments, as in D3. It is the variance of the per-race estimates minus their mean sampling variance, floored at 0, computed for the same quantity (the contrast to the same anchor, d_c or g).
    - Per-race estimates come from the B2 form fitted to each past race of the training window, on the B2 history sample (D16).
    - Each race's sampling variance comes from the same driver-block bootstrap as the current race.
    - A past race contributes only if the quantity is estimable in its fit and in every bootstrap draw.
  - **Estimable:** the quantity lies in the row space of the within-driver design (the full-rank condition, per parameter).
  - **At least 3 informative drivers:**
    - for δ_c, drivers with laps on c and on another C-code in the fit;
    - for d_c, drivers with at least 2 laps on c at different tyre ages;
    - for g, drivers with laps in at least 2 stints.
  - **Bootstrap:** if a parameter is not estimable in any draw, it is not updated (decision 4).
  - **Rank and convergence, per parameter.** This applies to every fit: the current-race fit, each of its bootstrap draws, and each past-race fit and draw used for τ².
    - Every fit runs B2's rank check before the Huber IRLS. A rank-deficient design is fitted on a reduced full-rank parameterisation: a basis of the row space of the within-driver design X.
    - A parameter counts as not estimable in that fit only if e_j is not in the row space of X. Only those parameters are blocked:
      - in the current-race fit, they are not updated;
      - in a bootstrap draw, they are not updated;
      - in a past race, that race is left out of that parameter's τ².
    - **Safety net:** a fit not converged after 10,000 iterations yields no estimate at all.
      - If the current-race fit does not converge, nothing is updated and the forecast is B2's.
      - If any current-race draw does not converge, nothing is updated.
      - A past race with an unconverged fit or draw is left out of τ².
      - B2 + race fits use this higher cap; B2 is unchanged at 100.
    - The update summary reports "not estimable" and "not converged" as separate reasons.
    - **History of this rule** (all after the first real B0–B2 errors and before any B2 + race error):
      - **First rule:** a rank-deficient fit yielded no estimate at all. One rank-deficient draw blocked every parameter, and a past race with one rank-deficient draw was left out of τ² entirely. It was fixed because, in the first run of the synthetic recovery check, a rank-deficient bootstrap draw (122 laps, rank 5 of 6) made the IRLS cycle with period 2.
      - **Changed to the per-parameter rule** because forecast-only scans of the 2024 origins (no errors) showed that whole-draw blocking makes updates very rare. Over all 676 eligible 2024 origins:

        | | First rule | Per-parameter rule |
        |---|---|---|
        | Origins with any update | 129 (19 %) | 335 (50 %) |
        | δ updated | 0 origins | 221 origins |
        | d updated | 129 origins | 312 origins (579 of 1,693 parameters) |
        | g updated | 129 origins | 335 origins (of 675) |

        By origin start lap (164, 215, 234 and 63 origins in the bins 1–15, 16–30, 31–45 and later), origins with a g update went from 1 / 37 / 69 / 22 to 2 / 123 / 154 / 56, and with a δ update from 0 / 0 / 0 / 0 to 1 / 82 / 94 / 44.

        These scans were computed before the restart-lap erratum; the corrected denominators are 1 lower (675, 674, 163). D18 is not revisited.
      - **Real 2024 fits:**
        - current-race fits: 198 of 674 rank-deficient;
        - current-race bootstrap draws: 10,885 of 51,000 rank-deficient and 6 not converged;
        - past-race fits: 4 of 49 rank-deficient;
        - past-race draws: 951 of 4,900 rank-deficient. Under the first rule, a past race with even one of these draws was left out of τ², which explains why no δ contrast reached 10 per-race estimates.
  - **Combination:** for the updated set U, θ̂ = θ_hist + Σ_hist (Σ_hist + Σ_race)⁻¹ (θ_race − θ_hist). This is the precision-weighted mean written without inverting Σ_race.
  - **Update summary:** reports how often each rule blocked an update.
  - **Coverage** (2024 history, before any B2 + race error): over the 24 nominated 2024 events, 29 of the 72 δ contrasts between nominated C-codes have fewer than 10 per-race estimates in the window. These are mostly contrasts with the hardest nominated code and contrasts involving C5.

**Synthetic recovery check of B2 + race.** Criteria (a)–(c) and the design are in `config/model.toml`, `[race_update_check]`, approved before the first run. The check is `synthetic/b2race_recovery.py`; `tests/test_b2race_recovery.py` runs the same assertions on 3 seeds.
- **Design:** E1 design (41 races, races 1–20 history only, noise 0.39 s), with per-race shifts N(0, SD): δ 0.15 s, d 0.01 s/lap, g 0.012 s/lap. 10 seeds, `[race_update]` settings.
- **Result:** passed under both rules. "First" is the whole-fit rule, "per-parameter" the current rule (above).
  - **(a) Updated parameters are closer to each race's truth than the history values.** Mean absolute error, history → updated (number of updated origin-parameters):

    | Parameter | First | Per-parameter |
    |---|---|---|
    | δ contrasts | 0.186 → 0.059 s (7,382) | 0.187 → 0.061 s (7,987) |
    | d | 0.0080 → 0.0037 s/lap (11,073) | 0.0080 → 0.0041 s/lap (14,350) |
    | g | 0.0093 → 0.0019 s/lap (3,691) | 0.0093 → 0.0024 s/lap (4,880) |

  - **(b) MAE ratio with shifts** (B2 + race / B2 at h = 5, 10, 15; limit 1.00): first 0.899, 0.892, 0.886; per-parameter 0.889, 0.878, 0.868.
  - **(c) MAE ratio without shifts** (limit 1.01): first 1.0000, 1.0001, 1.0001; per-parameter 1.0000, 1.0002, 1.0002.
- **Recorded, not asserted:**
  - **τ² recovery:** at the first scored window, the mean estimated τ² is close to the true variance with shifts (g 1.51·10⁻⁴ against 1.44·10⁻⁴; d 0.85–1.02·10⁻⁴ against 1.00·10⁻⁴; δ contrasts 4.7–5.5·10⁻² against 4.8·10⁻²). The past-race fits are all full rank here, so τ² is the same under both rules.
  - **Without shifts (true τ² = 0):** the floored estimate is positive by chance in part of the windows. Parameters then update at some origins and move away from the truth (per-parameter: δ 0.0066 → 0.0103 s, d 0.0004 → 0.0006 s/lap, g 0.00015 → 0.00016 s/lap), and MAE is unchanged to four digits.
  - **Update rate by origin start lap, with shifts** (laps 1–15 / 16–30 / 31–45 / later):

    | Parameter | First rule | Per-parameter rule |
    |---|---|---|
    | δ, d and g (the same under the first rule) | 0 / 0.18 / 0.91 / 1.00 | — |
    | δ | — | 0 / 0.27 / 0.94 / 1.00 |
    | d | — | 0.001 / 0.51 / 0.99 / 1.00 |
    | g | — | 0.001 / 0.54 / 1.00 / 1.00 |

  - **Blocked updates, with shifts:**

    | Parameter | First rule: current fit rank-deficient / a draw rank-deficient / drivers | Per-parameter rule: not estimable / not estimable in a draw / drivers / a draw not converged |
    |---|---|---|
    | δ | 2,224 / 3,553 / 1,003 | 2,032 / 2,996 / 1,144 / 3 |
    | d | 3,336 / 6,803 / 31 | 2,232 / 4,538 / 74 / 49 |
    | g | 1,112 / 2,273 / 5 | 744 / 1,255 / 190 / 12 |

  - **Fits by outcome, per-parameter run:**

    | Fits | With shifts | Without shifts |
    |---|---|---|
    | Current-race fits rank-deficient (reduced fit) | 1,112 of 7,081 | 1,112 of 7,081 |
    | Current-race bootstrap draws rank-deficient | 79,769 of 633,700 | 62,200 of 535,800 |
    | Current-race bootstrap draws not converged | 17 | 13 |
    | Past-race fits, all full rank | 400 | 400 |
    | Past-race draws rank-deficient | 1 of 40,000 | 1 of 40,000 |

    The first run had 7 and 6 unconverged draws.

### D19 Δ_NI re-check (makes D9 operational)
- **Pair and timing:** B2 against B1 on the common scored set, before any D9 verdict.
- **Interval definition (all D9 and D17 intervals):** normal approximation with a race-cluster bootstrap SD: estimate ± z × SD, z = Φ⁻¹(0.95) = 1.645 for the 90 % interval (`ci_level`). The SD comes from B = 1000 race-cluster resamples with a fixed seed (`[metrics]` in config). Percentile intervals are not used: with about 20 races their tails are unstable, and the power factor below holds only under the normal approximation.
- **Check:** SD = bootstrap SD of the paired MAE difference at h = 5 and h = 15. Δ_NI = 0.01 s is adequately powered if (Φ⁻¹(0.95) + Φ⁻¹(0.80)) × the larger SD = 2.49 × SD ≤ 0.01 s: with zero true deterioration, the upper 90 % bound then falls within the margin with 80 % probability (`noninferiority_power`).
- **If not:** Δ_NI stays 0.01 s, a practical margin, and every non-inferiority result is labelled *underpowered*. Consequence: the non-inferiority condition then rejects groups more often than intended, which biases M6 toward fewer features. This is reported, never compensated by widening the margin. A non-inferiority failure counts as a fail under D9 even when the test is labelled underpowered.

### D20 If B2 does not beat B1 (rule for M6)
The result is reported as it is. B2 remains the structural model for the feasibility gate, the strategy layer and the GBM base, as the contract requires. A failure is diagnosed, never patched.

### E1 recovery of B2 (acceptance on synthetic data)
B2 is fitted on real data only after these pass, on the generator (`synthetic/generator.py`):
- over 20 seeds of the correct variant, every parameter is within 3 seed-replication SDs of the truth, and the bias of the seed mean is at most 3 SD/√20;
- the walk-forward MAE is at most 1.10 × the MAE of forecasts with the true parameters;
- both hold with Student-t noise (4 degrees of freedom) and with AR(1) noise (ρ = 0.43, N4);
- the bias under the tyre-management variant is recorded, not asserted.

**Design** (approved before the run; values in `config/model.toml`, `[e1]`): 41 races per seed, mirroring development. Races 1–20 are history only (as 2023) and races 21–41 are scored (as 2024). Parameters are compared from the fit at the start of race 21 (20 races of history, the weakest realistic case); the MAE ratio uses races 21–41 only. Noise SD 0.39 s (N4 robust residual SD). The oracle uses the true δ, d and g with μ from the same t0 procedure, so the ratio isolates the cost of estimating the history parameters; the MAE of the noise-free truth is reported as context. The generator does not slow race laps 2–5, so E1 does not test the μ fallback (D16).

**Result:** passed for Gaussian, Student-t and AR(1) noise (`synthetic/b2_recovery.py`, `tests/test_b2_e1.py`). Under correct specification, parameter estimation costs at most 0.05 % of MAE; the gap to the noise-free truth (4–8 %) comes from estimating μ at t0. The generator has one g and d per compound for all races, so the seed SDs say nothing about precision on real data.

**Tyre management (recorded, not acted on):** B2 underestimates degradation by about 40 % for C1 and C2 (C3 stints never exceed the management threshold), while `g` is nearly unbiased (+0.0004 s/lap). The biased fit has a lower forecast error than the true parameters (B2/oracle MAE 0.98–0.99), so on-policy prediction error cannot reveal the bias. Consequence for M7: model-implied strategy comparisons are biased towards longer stints (fewer stops).

**Unsupported compounds in 2024 (correction).** An earlier version of this note said the prior for unsupported compounds never fires in 2024. That conflated "has history" with "supported". A C-code is unsupported in a race's training window when `A_max` is None on the B2 history sample ([`evaluation.md`](evaluation.md#data-support)); the flag is per origin and from support alone, and the prior then applies to B1 and B2 (an unsupported C-code is not fitted, D16). In 2024 it fires for 3 eligible origins, all C5 (SOFT) at races 9515 and 9523: C5 has history there but fewer than 10 stints at every tyre age. The prior is tested on synthetic data; 3 origins cannot validate it in development, and they are reported as their own row.

## M6 decisions

Pre-registered before any M6 result, in two commits: the verdict rules (D21–D29, D43, D45, D46), then the model and feature specifications (D30–D42), the second before the first M6 diagnostic (the non-dry origins check). Values are in `config/evaluation.toml` (`[d9]`, `[diagnostics]`, `[conformal]`) and `config/model.toml` (`[gam]`, `[gbm]`, `[features]`, `[gam_check]`, `[gbm_check]`). The choices between options named below were made by the user before any M6 result. Provenance tags as above; *post-M5* means defined after the M5 2024 results were seen.

**Recorded facts at this point.**
- No per-race *paired* differences exist in the repository or reports; only per-race signed errors per model are published ([`reports/m5_baselines.md`](../reports/m5_baselines.md)).
- The h = 10 intervals of B1 − B0 (−0.017 s, −0.080 to +0.046) and of B2 + race − B2 (−0.036 s, −0.074 to +0.002) already contain 0. Both fail D9's interval condition, so these two verdicts are predetermined; M6 reproduces them under the rules below and reports them as predetermined. After the tyre-passage erratum the intervals are −0.020 s (−0.083 to +0.043) and −0.038 s (−0.076 to +0.001); both still contain 0.

### D21 M6 freeze (structural)
Every D22–D46 setting is frozen at its pre-registration commit, before any M6 result; the model and feature specifications are committed before the first M6 diagnostic. A later change is recorded with what had been seen and why, as in the D18 rule history.

### D22 D9 stability, operational (post-M5)
- The halves are 2024 rounds 1–12 and 13–24, by event order.
- The per-race sign is that of the paired pooled MAE difference at h = 10.
- Races without h = 10 targets are left out.
- A zero difference counts as not the same sign.

### D23 Practical-gain floor (post-M5)
`max(0.01 s, 0.10 × (B2_MAE − 0.43 s))`, one constant for all M6 verdicts. `B2_MAE` = 0.6597 s, the M5 S7 B2 pooled MAE at h = 10 on the D17 common set (after the restart-lap erratum). Floor = max(0.01, 0.10 × 0.2297) = **0.0230 s**. After the tyre-passage erratum the S7 B2 MAE is 0.6603 s; D23 stays 0.0230 s (frozen by D21); recomputing gives the same value, recorded only.

### D24 Ladder chain (post-M5)
- Ladder: B0 < B1 < B2 < GAM < GBM. A rung is retained iff it passes D9 against every model below it, whatever those models' own verdicts ([`forecasting.md`](forecasting.md#model-ladder)). D20 keeps B2 as the structural base. (GAM not admitted: D47)
- The D12 increment (B2 + race) is judged only against B2 and is not a ladder model. The GAM and GBM against B2 + race are descriptive. (GAM not admitted: D47)
- The final T1 model is the highest retained rung; if none is retained above B2, it is B2, or B2 + race if the increment passed. If both B2 + race and a higher rung pass, the higher rung is final and B2 + race is reported beside it.

### D25 Non-inferiority labelling (structural, D19)
Every comparison reports its own SDs and always carries the D19 *underpowered* label. A non-inferiority failure is a D9 failure.

### D26 No rescue for B2 + race (post-M5)
One verdict on the M5 S8 forecasts with the locked `[race_update]` and `[metrics]`: no other bootstrap size, seed, interval level, subset or D18 setting. "Borderline" is reported, never acted on.

### D27 Common-set invariance (structural, D17)
Every M6 T1 model forecasts every row of the common scored set; otherwise the stage stops and is reported. The set is never shrunk.

### D28 Extreme per-origin errors and errata (post-M5)
- **List:** per model on the common set, the 10 origins with the highest MAE over their targets at stint laps ≤ 15, each with robust z = (MAE − median) / (1.4826 × MAD); plus every B2 target lap with |error| > 5 s. Columns: keys, start lap, number of targets, end type, μ fallback, unsupported flag, and the B0 laps with their exclusion reasons.
- **Detector only:** no exclusion, no metric change.
- **Errata:** opened only on record-level evidence independent of forecast errors (timing, race control, pit and stint records), applied to every rung at once. An erratum after any verdict triggers a rerun of every verdict, with the earlier verdicts reported beside the new ones.

### D29 Non-dry origins (post-M5)
B2 + race update rates are reported with dry-only denominators; the all-eligible figure is a labelled secondary.

### D30 GAM implementation (structural; D7)
- Huber IRLS with D4's k, on the within-driver-race transform as in B2; training sample as D16.
- **Age term:** one cubic P-spline per supported C-code on ages 1…A_max(c), constrained to exactly 0 at the reference age (6, D1), with the δ_c contrasts as in B2.
- **Trend term:** s(l) on race laps ≥ 6 with a sum-to-zero constraint over the training laps. Its linear part lies in the null space of the second-order penalty and replaces −g·l. `g_GAM` = minus the least-squares slope of the fitted s(l) over the training laps.
- **Smoothing:** per-penalty coordinate GCV over the D7 grid, in a fixed order (age splines in C-code order, then s(l)), 2 sweeps.
- **Beyond A_max(c):** linear continuation with the boundary slope of the age spline (chosen over falling back to B2's `d_c`). The share of target laps beyond A_max(c) is reported for every model.
- Unsupported C-codes take the prior for unsupported compounds; μ̂ and its fallback as D16.
- **Synthetic check** (`[gam_check]`, run once and recorded before any real GAM fit; E1 design): (a) on the linear generator, GAM MAE ≤ 1.01 × B2 MAE, and `g_GAM` and the age effect at every supported age within 3 seed-replication SDs of the truth, with seed-mean bias ≤ 3 SD/√seeds; (b) with a cliff at age 10 (inside the ages scored at stint laps ≤ 15, below every censoring age) and an extra slope of 0.5 s/lap per lap (the generator default; an implementation check, so the signal is clearly detectable), GAM MAE < B2 MAE and a smaller mean age-effect error than B2's at ages ≥ 10; (c) the tyre-management bias and the λ chosen per window are recorded, not asserted. The 1.01 ratio is a declared value. If the check fails, it is reported and M6 stops; tolerances and signal sizes never change after the run. A code change is allowed only for a demonstrated implementation bug, and the rerun is recorded beside the failed run, as for the B2 + race recovery check in M5. (GAM not admitted: D47)
- **Implementation notes (before any GAM code or result):**
  - **Basis:** 10 equally spaced interior knots per term (`age_knots`, `lap_knots`), so 14 cubic B-spline columns, on ages [1, A_max(c)] of the window and on race laps [6, L_max], L_max being the largest race lap in the training sample; rebuilt in every window.
  - **Outside the ranges** (ages above A_max(c); race laps below 6 or above L_max) each term continues linearly with its analytic derivative at the nearer boundary. Training uses the same rows, so laps at ages above A_max(c) stay in the D16 sample. Forecast laps outside the race-lap range are counted.
  - **Constraints** are absorbed into the basis (null space of the basis row at age 6, so f_c(6) = 0 exactly; null space of the column sums over the training laps, so Σ s(l) = 0), and the penalties are transformed with it. With equal knot spacing the unpenalised part is d_c(a − 6) and a centred line in l: the GAM nests B2, extrapolation included. δ_c are contrasts to the lowest fitted C-code, as in B2; the fit is missing exactly when B2's rank check fails on the same sample.
  - **Fit:** penalised weighted least squares on the driver-race-centred columns (the intercepts are unpenalised and profiled out exactly), inside D4's IRLS with the scale re-estimated every iteration, D4's convergence fallback included.
  - **GCV** of a candidate λ vector at its converged fit: n Σ w r² / (n − edf)², with w the final Huber weights and edf = number of driver-race groups + trace of the penalised within hat matrix. The coordinate search starts every λ at 1000; exact ties go to the larger λ.
  - **g_GAM:** unweighted least squares, one row per training lap.
  - **Prior for unsupported C-codes:** built from δ_c and d_c^GAM, the unweighted least-squares slope of the fitted f_c(a) on a over that C-code's training laps.
  - **Synthetic check:** seeds 0–19 (E1); 41 races, noise 0.39 s, Gaussian; (a) generator defaults; (b) cliff at age 10 for every C-code, slope 0.5; (c) the tyre-management variant. Truth: the generator's tyre effect minus its value at age 6; B2's age effect is d̂_c(a − 6). Parameters from the fit at the start of race 21. MAE on the common set of both models.
    - (a): GAM / B2 MAE ratio ≤ 1.01 at each of h = 5, 10, 15 (stint laps ≤ h, pooled over seeds), as E1 checks each horizon; the pooled ratio at stint laps ≤ 15 is context. g_GAM and the age effect at every (c, a), a from 1 to the smallest A_max(c) over seeds and a ≠ 6, under E1's per-seed 3-SD rule and seed-mean bias rule.
    - (b): GAM MAE < B2 MAE at stint laps ≤ 15; mean |age effect − truth| over seeds, C-codes and every age ≥ 10 supported in every seed, GAM < B2. Ages 10–15 are recorded as context.
    - (c), λ per window and the preconditions (share of scored target laps at ages ≥ 10, A_max(c) at race 21) are recorded.
  - Development uses seeds 1000–1019 only; the slow test runs three of them and asserts execution only. No check criterion is computed before the recorded run.
  - **Expectation, stated in advance:** (a) applies E1's per-seed 3-SD rule and seed-mean bias rule to the age effect at every supported age of every C-code and to g_GAM, many more comparisons than E1's six parameters, so a correct implementation can fail by chance. A failure is reported under D30 (M6 stops), never handled by changing tolerances.

### D31 GBM training target (structural; D8)
- **D8 literally:** race-cross-fitted out-of-fold B2 residuals. K = 5 contiguous race folds by race order within the training window, an implementation choice within D8.
- **Target:** for each clean training lap at race lap ≥ 6 (the B2 sample), lap time − (μ_ir + δ_c + d_c (a − 6) − g · l), with δ, d and g from the B2 fit on the other folds, and μ_ir the Huber location of the driver's partial residuals in that race under those parameters.
- Laps on a C-code unsupported in their fold's fit are dropped from the targets and counted.
- **As-of features:** every feature of a training row is computed as of that row's stint start (stint 1: the race start); every history-derived feature as of that row's race start.
- **Loss and determinism:** Huber, alpha = 1.345 × the robust SD of the targets; deterministic, one thread, seed 0.
- **Minimum training data:** at least 2,000 rows and 2 early-stopping races; otherwise the GBM equals B2 for that window, and the window is counted.
- **Synthetic check** (`[gbm_check]`, run once and recorded before any real GBM fit; E1 design): (a) on a generator without residual structure, GBM MAE ≤ 1.01 × B2 MAE; (b) with a per-team degradation shift (10 teams, SD 0.02 s/lap per lap of tyre age) and F3a as the only group, the GBM recovers at least half of the oracle gain (oracle = B2 plus the true team shift). The team shifts are one fixed pattern, drawn once and shared by all seeds, so the seed replication measures detectability rather than the draw of the signal; the size is the one at which the oracle gain is at least 5 seed SDs with a margin for the 50 % recovery requirement (13.1 SDs, gain about 0.028 s, from the generator alone). The share 0.50 and the 1.01 ratio are declared values; they cannot be derived from the generator's parameters without running the check. If the check fails, it is reported and M6 stops; tolerances and signal sizes never change after the run. A code change is allowed only for a demonstrated implementation bug, and the rerun is recorded beside the failed run, as for the B2 + race recovery check in M5.
- **Disclosure:** the in-race μ_ir absorbs the driver's level in each training race, so this GBM is not expected to correct the level error of μ̂ at t0 (the post-stop bias). A target built from walk-forward forecast errors was considered and is not used in M6 in any form; it would be a post-M5 amendment of D8.
- **Implementation notes (before any GBM code or result):**
  - **Training window** per target race: its B2 history (D16), restricted to the C-codes supported in it; races in race order by race start (session keys are not chronological in the development data).
  - **Cross-fitting:** the window's races split into 5 contiguous folds (`numpy.array_split`: the first folds take one race more); per fold, B2 refitted on the other folds with support recomputed on them (D16).
  - **μ_ir:** Huber location (D4's k, the fold fit's scale) of the driver's partial residuals over the fold's laps of that race.
  - **Dropped laps:** a lap whose C-code has no fitted value in its fold's fit, and every lap of a fold whose fit is rank-deficient, is dropped from the targets and counted.
  - **LightGBM 4.7.0** (pinned in `uv.lock`): objective `huber` with alpha = 1.345 × the MAD-based SD of the fitting rows' targets; `num_leaves` 7, `min_data_in_leaf` 200, `learning_rate` 0.05, at most 2,000 trees; every other parameter at the library default.
  - **Early stopping:** the last ⌊0.2 × n⌋ races of the window form the early-stopping set, the others the fitting set. Training stops after 100 rounds without improvement of the Huber metric (same alpha) on that set; the best iteration is used, with no refit on all races.
  - **Fallbacks:** fewer than 2,000 fitting rows, or fewer than 2 early-stopping races with rows, makes the window's GBM equal to B2, counted with its reason. A window without a B2 fit has no forecast.
  - **Determinism:** `deterministic` true, `num_threads` 1, `seed` 0, `force_col_wise` true; rows in a fixed order.
  - **Forecast:** the B2 forecast (the same walk-forward fit and μ̂) plus the predicted residual. Base features exactly D32: C-code index (the code's integer), target tyre age, target race lap; then the admitted groups' columns. Missing values stay missing (LightGBM's own handling).
  - **Fallback rows:** a target lap whose C-code is unsupported in the window, or whose tyre age exceeds A_max(c) of the window, takes the B2 forecast bit for bit.
  - **Generator extension** (`synthetic/teams.py`): team = driver // 2 (10 teams). One pattern `default_rng(10000).normal(0, sd, (10, C-codes))`, not centred; each lap gains `shift[team, c] × (age − 2)`, with 2 the generator's reference age, as in the sizing. With sd 0 (the default) the data are returned unchanged.
    - Why a separate module: `synthetic/generator.py` is hash-locked from the M5 rerun and the lock helper refuses it once changed, so it stays byte-identical.
  - **F3a in the check** (synthetic only; the real-data gate is closed, D35/s10): as of each race start, from that race's window with team as the lineage.
    - D35's chronological halves and cell rule, and `team.fit_half` on each half and on the whole window.
    - τ² = the covariance of the halves' shifts, clipped at 0; noise variance v = the variance of the halves' difference / 4.
    - F3a = ŝ_window × τ² / (τ² + v). Missing for a cell not included, and for a window with fewer than 3 cells or a rank-deficient fit.
  - **Check design:** E1 (41 races; races 1–20 history only, 21–41 scored; noise 0.39 s); seeds 0–9. MAE is pooled over seeds at stint laps ≤ h, on the common set of every forecast.
  - **(a):** generator without team signal, GBM on the base features only: GBM / B2 MAE ≤ 1.01 at each h = 5, 10, 15, as E1 and S8 check each horizon.
  - **(b):** team signal at sd 0.04 (below), GBM on the base features plus F3a. Share = (B2 MAE − GBM MAE) / (B2 MAE − oracle_R MAE) ≥ 0.50 at each h = 5, 10, 15.
    - **oracle_R:** the B2 forecast plus the cell mean of (noise-free lap time − B2 forecast) by team × C-code × target tyre age, over the aligned target laps of the seed's scored races. It is the best correction available from (b)'s inputs, with no noise fitted.
    - **Noise-free lap times:** the same seed with noise sd 0; plans and offsets are drawn before the noise.
    - **oracle_A** (recorded, descriptive): B2 fitted, and μ̂ computed, on lap times without the team effect, plus the true effect at the target lap. This is the sizing's oracle; the share against it is recorded.
  - **Development seeds:** 1000–1009, used for the sizing below and for development runs; the slow test runs 1000–1002. No check criterion is computed before the recorded run.
  - **Pre-run findings** (generator only, seeds 1000–1009, no GBM fit):
    1. **oracle_A is not reachable.** At sd 0.02 its gain is 0.055 / 0.061 / 0.073 s at h = 5 / 10 / 15, against the sized 0.028 s. The sizing script ignored what μ̂ at t0 absorbs: the team effect on the driver's earlier laps, often on another C-code. An oracle adding the true slope deviation in B2's form reaches −0.07 / 0.04 / 0.20 of oracle_A's gain.
    2. **gain_R at sd 0.02** is 0.0115 / 0.0183 / 0.0308 s: 3.6 / 4.9 / 8.1 seed SDs.
    3. **The ratio plateaus.** Over sd 0.03–0.10, gain_R / seed SD stays near 4.3 / 5.7 / 8.2. The between-seed SD scales with the signal (the fixed pattern's pass-through, not lap noise).
  - **D21 records** (corrections before any GBM result; what was seen: the generator numbers above only, no GBM output):
    - **oracle_R** replaces oracle_A as (b)'s denominator, and the 0.50 share applies at each h.
    - **The detectability rule is withdrawn** (oracle gain ≥ 5 seed SDs): by finding 3, no size meets it.
    - **Size 0.04:** the smallest value of the grid 0.03, 0.04, 0.05, 0.06, 0.08, 0.10 (declared before it was computed) with gain_R ≥ 0.028 s, the gain D31 sized for, at every h.
      - At 0.04: gain_R 0.034 / 0.053 / 0.088 s; smallest per-seed gain_R 0.021 / 0.033 / 0.068 s; gain_R / gain_A 0.19 / 0.27 / 0.38.
      - It lives in `m6_run.py` as `S12_TEAM_DEGRADATION_SD`, an override of the locked `[gbm_check] team_degradation_sd = 0.02`; the record carries both values.
    - **Last change to (b):** if any further obstacle to (b) appears before the run, (b) becomes descriptive (computed and recorded, not decisive) and (a) alone decides.
  - **Expectation, stated in advance:**
    - (a): the GBM can only fit noise, and early stopping on held-out races limits it, so a correct implementation is unlikely to exceed 1.01. The chance is not quantified, because no GBM run exists.
    - (b): oracle_R's correction is a cell mean of the scored races' noise-free truth. The GBM must learn the same correction from F3a and tyre age, with 7-leaf trees, on cross-fitted residuals centred on the in-race μ_ir rather than on μ̂ at t0. A share below 0.50 is a real possibility, likeliest at h = 5, where gain_R is smallest (0.034 s).
    - A failure is reported under D31 (M6 stops) and is never handled by changing tolerances.

### D32 GBM base features (structural)
Exactly B2's inputs: C-code index, target tyre age and target race lap (D16 forecast). Nothing else enters except through an admitted feature group.

### D33 Feature-group contents (structural)
- **F1:** `new_set`, `tyre_age_at_start`.
- **F2:** the D3 shrunk circuit and season deviations of g and of `d_c`, gated by both D3 conditions. **Not admitted to the GBM** ("untestable in development"): computed as of each training row, it is constant on almost all rows, since the gate opens only in the last three 2024 windows.
- **F3a:** the empirical-Bayes team × C-code degradation deviation; **F3b:** its driver analogue, tested only if F3a is kept. Both only if the D35 gate admits F3.
- **F4:** the last track temperature before t0, and its change against the last record at or before t0 − 15 minutes.
- **F5:** the last gap to the car ahead before t0, and the position change over the 5 laps before t0. These are pre-stop values; the post-stop gap is unknown at t0 (a stated limitation).
- **F6:** the practice long-run slope (same C-code), the compound-matched qualifying gap, and the ATA flag.
- Missing values stay missing. Every value is as of the row's own checkpoint (D31).
- **Implementation notes (before any feature stage runs):**
  - **Rows:** every T1 origin at its t0, and every GBM training stint (a stint with D16 training laps in a dry race) at its D31 checkpoint: the stint start (the out-lap start, as an origin's t0), and the race start for stint 1. A training stint's laps share its features.
  - **F1** is the fitted set, which the T1 contract adds at the stint's out-lap start (stint 1: its first lap's start, minutes after the race start, when the stint record becomes available); missing if that lap has no start time.
  - **F4:** `track_temperature` of the race session's weather records; the last record by `available_at` before t, and its change against the last record with `available_at` at or before t − 15 min (`f4_temperature_change_min`); missing when either is absent.
  - **F5 gap:** `interval` of the driver's last interval record by `available_at` before t, in seconds. A car ahead a lap or more ahead (a lap string) and the race leader (no interval) are missing, with the kind recorded; a car ahead in the pit lane has no separate rule (the interval as recorded). The value is pre-stop: the last record before t0 falls in the in-lap or the pit lane.
  - **F5 position change:** L = the driver's last lap available before t; position at the start of lap L − 4 (the last position record dated at or before it) minus the last position record before t (positive = places gained), over laps L − 4…L, the in-lap included; missing with L < 5 (`f5_position_change_laps`; no shorter window) or without a record at either boundary. Stint 1 at the race start has no laps: missing.
  - **F6 long-run slope:** practice sessions of the meeting that ended before t; per practice stint, the driver's clean laps on a dry compound with the row's C-code, kept within ±3 % of the stint median (`long_run_band`), at least 6 kept (`long_run_min_laps`), OLS slope on tyre age (N6); several runs → the lap-weighted mean of their slopes; missing without one.
  - **F6 qualifying gap:** the driver's best clean qualifying lap on their softest dry compound with a clean lap, divided by the best clean lap of any driver on that compound, minus 1 (N6); only the Grand Prix qualifying session (not sprint qualifying), if it ended before t; missing otherwise.
  - **F6 ATA flag:** true at the 2023 Hungarian and Italian Grands Prix (alternative tyre allocation, [`data_quality.md`](data_quality.md)), announced before the weekend, so a schedule property; never missing. 2025 is reviewed in M8.
  - **Sprint weekends:** no special rule. The database holds no sprint-session laps, so only FP1 can give a long run, and the qualifying gap uses the Grand Prix qualifying.
  - **Session gate:** an F6 value uses only sessions whose scheduled end is before t, and only laps available before t with lap deletions in force at t.
  - **F3:** not admitted (gate), D35/s10; nothing is computed. L12 is covered by the s10 tests.
  - **F2** (not admitted to the GBM, Q8b): the D3 gate per parameter (g and d_c per C-code) as of each row's race start, counts only. Edition values are in-sample B2-form fits of each earlier dry race (race lap ≥ 6, all its C-codes; rank-deficient races are absent). Pairs: circuits with exactly one fitted race in each of the history's two seasons. Open iff at least `min_pooled_edition_pairs` (10) pairs and the 5 % circuit-bootstrap quantile of τ² (covariance, clipped at 0) is above 0. The bootstrap runs only when the pair condition holds, with B = 2000 (as N3) and seed 0, in code because `[shrinkage]` is locked.
  - Features are never compared with lap times, residuals, B2 errors or any target; the stages report counts and missingness only.

### D34 Ablation (structural; D9)
- Forward in `group_order` over the admitted groups: F1, F3a (then F3b), F4, F5, F6. The reference is GBM(base + kept groups); a group is kept iff it passes D9 against that reference.
- The GBM-base − B2 difference is printed with every group verdict.
- The final GBM(base + kept) gets the D24 rung verdict and is labelled post-selection (its groups were chosen on 2024). GBM-base against the incumbent is descriptive.
- If the GBM is not retained, no feature group is retained.

### D35 F3 gate (2023-outcome)
Between-team variance τ²_team of team × C-code degradation deviations from the pooled `d_c`, by method of moments on 2023 only, as the D3 estimator. F3 is tested iff the 5 % race-bootstrap quantile of τ²_team is above zero; otherwise F3 is recorded "not admitted (gate)" and skipped. Team lineage across seasons comes from a reference table with a source.
- **Implementation notes (before any 2023 computation):**
  - **Sample:** the D16 training laps (clean, dry, race lap ≥ 6) of the 2023 dry races. Each half (below) is a training window with its own C-code support. The team is the race session's `team_name`, mapped to a lineage id by `config/reference/team_lineage.csv` (2023 and 2024 rows; 2025 rows are added in M8). A training lap without a team, or with an unmapped name, stops the stage.
  - **Two editions:** the chronological halves of the 2023 dry races by event order (10 + 10). A team × C-code cell is the unit, as a circuit is in D3. The covariance across halves measures the component that persists through the season, the part a history feature can use, and needs no sampling-variance model.
  - **Deviation:** per half, one joint Huber fit of B2's form, μ_ir + δ_c + (d_c + s_tc)(a − 6) − g·l, on the within-driver-race transform with D4's k and B2's IRLS, scale rule and fallback. Within each C-code the shifts of the included cells sum to zero weighted by laps (absorbed into the basis), so `d_c` is that half's pooled slope. Laps of cells that do not enter stay in the fit at the pooled `d_c`.
  - **Cells:** a cell enters iff it has clean training laps in at least 3 races in each half (`min_races_per_age`). Dropped cells are counted by reason. Fewer than 3 cells stops the stage.
  - **Estimator:** τ²_team = the covariance over the included cells of the two halves' shifts (ddof 1), unweighted and pooled over C-codes into one value, clipped at 0 (`pooled_edition_variance`, as D3); the unclipped value is recorded. σ²_edition is reported only, with each cell's sampling variance taken as its variance over the bootstrap draws.
  - **Race bootstrap:** B = 1000, seed 0. Each draw resamples the dry races with replacement within each half (stratified); a repeated race's driver-race groups are relabelled. Both half fits are refitted. The cell set is fixed on the original sample; in a draw a cell enters iff it has training laps in both halves. A draw with fewer than 2 cells, a rank-deficient fit or a fit that raises counts as τ² = 0 and is counted; on the original sample any of these stops the stage.
  - **Added during implementation, before the s10 run:** a cell enters only if its C-code has at least 2 included cells (the constraint would fix a lone cell's shift at 0), applied per draw too; it dropped no cell in the original sample.
  - **Added during implementation, before the s10 run:** C-code support is fixed per half on the original sample and not recomputed in draws.
  - **Gate:** q05 = `np.quantile(draws, 0.05)` (linear interpolation, as N3). With B = 1000 the gate is closed iff more than 50 draws are 0, floored or failed.
  - **Rejected alternative:** a single fit on all of 2023 with τ² = variance of the cell deviations minus their mean sampling variance. It depends on the accuracy of the sampling variances; laps are correlated within stints and races, so a too-small variance would bias τ² up and open the gate spuriously.
  - **Expectation, stated in advance:** with half-season editions and N5's 0.58 % between-team share of slope variance, the gate may close. That outcome skips F3, as Q8a, and is never handled by changing the rule.

### D36 No combination (structural)
B2 + race is not combined with the GAM or the GBM in M6. (GAM not admitted: D47)

### D37 Conformal intervals (structural; D5)
- One signed error per origin per stint lap j; calibration on the origins of the 10 most recent source races before the target race, with at least 5 (D5, `[intervals]`).
- Quantiles at 0.05, 0.25, 0.75, 0.95: the ⌈(n + 1) q⌉-th order statistic for the upper and the ⌊(n + 1) q⌋-th for the lower ones; an index out of range gives an infinite bound, counted.
- Coverage of the 50 % and 90 % intervals and pinball loss are reported pooled over stint laps ≤ h for each horizon, and by compound and race. Races with too few source races get no interval and are counted. Nothing is tuned to coverage.
- Models: B2, the final T1 model, and B2 + race if its increment passed.

### D38 Source races (structural)
A 2023 race is a calibration source iff its B2 fit had at least 10 earlier dry races (chosen over 5). Source forecasts of the GAM and GBM follow their own rules, the GBM's D31 minimum included. (GAM not admitted: D47) The distribution of source-history sizes is reported. 2023 errors are never reported as metrics.
- **Implementation note (before any interval result):** a source race must itself be dry (`race_eligibility.dry`), because the intervals are for dry-race targets (D11). This keeps the non-dry 2023 races 9094 and 9149 out; 9149 had 11 earlier dry races.

### D39 Joint parameter bootstrap (structural; specification for M7)
Race-cluster resampling of the training races, B = 200 (D5), fixed seed; one index matrix per window shared by the pace parameters and the D14 pit loss; sample ID = b; a draw that fails in any component is dropped in every component and counted. Implemented in M7, where the strategy layer consumes it.

### D40 T2 (structural; D6)
Models B0 (flat), B1, B2 and the GAM (GAM not admitted: D47); targets after the D6 anchor through the end of the stint; stint 1 reported separately with the anchor noise floor. **Descriptive only**, no D9 verdict. Leakage test L13 applies to the un-normalised profile; the anchor normalisation is a declared retrospective step that uses only the anchor laps.

### D41 Leave-one-circuit-out (structural; development only)
Strict for B2, the GAM and the final GBM (GAM not admitted: D47): the history, the GBM cross-fits, its training rows and every history-derived feature exclude all races at the target circuit; pit loss takes the global path. Descriptive, no verdict.

### D42 Early origins (post-M5)
Every M6 comparison is also reported by origin start-lap band (1–15, 16–30, 31–45, 46+). Pre-race information enters only through F6 and T2; no practice-based parameter update is a variant in M6.

### D43 Multiplicity (structural)
No correction. At most 17 decisive D9 tests: 4 baseline verdicts, the GAM against B0, B1 and B2, at most 6 feature groups, and the final GBM against B0, B1, B2 and the GAM. (GAM not admitted: D47) The count is reported with every verdict table; the final GBM verdict is labelled post-selection.

### D45 Power reporting (post-M5)
- Per comparison: the paired SDs at h = 5, 10 and 15; MDE = max(floor, 1.645 × SD₁₀) + 0.842 × SD₁₀; and the non-inferiority pass probability at zero true change, Φ(Δ_NI / SD − 1.645). Nothing acts on these figures; the margin never changes (D19).
- **Expectation, stated in advance.** At SD₁₀ = 0.023 s (B2 + race − B2 in M5) the MDE is about 0.057 s; a true gain equal to the floor passes the interval condition with probability about 0.26; each non-inferiority arm at zero change passes with probability about 0.10–0.11 (SD 0.026–0.023 s). Feature groups whose M4 context size is below the MDE (F4: about 0.004 s/°C over about 4 °C, so about 0.016 s; context under D9) are expected not to pass.

### D46 Artefact pins and the M6 guard (structural)
The sha256 of every M5 artefact that M6 reads is recorded. The M6 runner uses the development role only, refuses on a hash mismatch, and refuses if a locked file changed since its lock commit, with per-stage allow-lists for code written after the pre-registration commits.
- **Implementation note (before any M6 result):** the hashes live in `config/m6_locks.toml`, written only by the runner's lock helper on a clean tree; the runner never parses this document. Added to D46 before any M6 result: the digests of the development database tables are pinned too, and each M6 stage records its provenance (inputs, consumed stages, outputs), with reruns after a recorded check or verdict kept beside the earlier result in an append-only change log.

### D47 GAM not admitted (post-result: decided after the S8 synthetic check)
Decided after the recorded S8 result (`reports/m6_models/s8_gam_check.json`), not pre-registered.
- **What was seen.** (a) correct variant: the GAM / B2 MAE ratios were 1.0008, 1.0006 and 1.0004 at h = 5, 10 and 15 (limit 1.01). g_GAM passed both rules. Of the 94 per-seed 3-SD comparisons (g_GAM and the age effect at every supported age except 6), 4 failed at 3.01 to 3.21 seed SDs: C1 ages 4 and 13, C2 ages 7 and 17. Every seed-mean bias criterion passed. (b) cliff variant: both criteria passed (MAE at stint laps ≤ 15: 0.326 against B2's 0.896; age-effect error at supported ages ≥ 10: 0.032 against 0.540). The check therefore failed under D30.
- **Stated before the run (D30).** The per-seed rule is applied to many more comparisons than E1's six parameters, so a correct implementation can fail by chance. A failure is reported under D30, with M6 stopping, and is never handled by changing tolerances.
- **Decision.** The GAM is not admitted. It is never fitted on real data, and M6 continues without it. The rule is the same as Q8a: a component whose gate fails is skipped. This replaces the earlier "M6 stops" under D30. There is no rerun, no new seed set and no change of tolerance. `forecast/gam.py` stays locked as it was when it failed (stage s8).
- **Consequences.** The ladder is B0 < B1 < B2 < GBM (D24). The GAM verdicts leave D43, which now allows at most 13 decisive tests. The GAM is dropped from D38 sources, D40 (T2) and D41 (leave-one-circuit-out).

## M3 limitations

| Limitation | Resolution |
|---|---|
| Practice and qualifying classification is structural only | Resolved for F6: a structural long-run filter (±3 % of the stint median, ≥ 6 laps; 70 % of eligible driver-weekends, 38 % on sprint weekends) and a compound-matched qualifying gap (`N6`) |
| Restarts within sessions | Accepted: no checkpoint lies inside practice or qualifying |
| Laps that are never available | Accepted: never released by construction |
| Practice stints without compound; unconfirmed or empty boundaries | Accepted: long runs use dry compounds only |
| 19 unmatched lap deletions | Accepted |
| Alternative tyre allocation | Compound-matched gap. It does not remove the distortion fully (2023 ρ 0.57 with those weekends, 0.68 without), so F6 marks these weekends |
| Support per walk-forward window | Adopted (`N1:walk_forward_a_max`): C1–C4 are supported in every 2024 window; C5 is unsupported in the first 7 windows |
| C5 and C1 thin | Accepted, with the support fallback and the unsupported-compound prior |
| Long tails after lap-1 red flags | Handled by contiguous `A_max` plus margin E |
| Labels move between events | Parameters by C-code; the prior uses relative labels |
| Reference age, contiguity age, age 2 | D1 |
| Forecast coverage | Reported by horizon; censoring diagnostic by end type (H8) |
| Single yellow | Accepted, recorded not excluded (+0.09 s mean, `N5:single_yellow`) |
| Double yellow | Exclusion kept: median +0.07 s against the same driver's neighbouring laps; 32 % slower than one robust SD (`N5:double_yellow`) |

## Notes for M7

- **Support:** the strategy layer uses support computed on the model's history sample (earlier dry races, race lap ≥ 6, as of the race start; the same as B1 and B2), not N1's counts, which are larger in 44 of 120 window × C-code cells of 2024.
- **Tyre management:** model-implied comparisons are biased towards longer stints (E1, above).
- **Long stints** (2024-outcome; first real run, `reports/m5_baselines.md`):
  - The T1 window validates forecasts only up to stint lap 15, while the simulator applies the pace model over whole stints within support.
  - M7 runs a descriptive long-stint check: the B2 forecast against the observed lap time at stint laps 16 up to the support limit, on 2024 long stints. Long stints are self-selected (survivor bias), and the check is reported with that caveat.
  - B2's mean degradation-slope error in the first real run is −0.016 s/lap (90 % interval −0.032 to +0.001). Over a long stint it compounds in the same direction as the E1 tyre-management bias (degradation underestimated).

## Open items after M5

Sources: [`reports/m5_baselines.md`](../reports/m5_baselines.md) and the notes above.

**M6**
- **First task: data quality (M3 erratum; [`data_quality.md`](data_quality.md#erratum-restart-laps-after-a-red-flag)).** It was found after the real S7, S8 and S10 results. A standing-restart lap after a red flag was classified clean: 2024 Japan, lap 3. The cause is that OpenF1 restamps lap 1 with the last restart time.
  - **Fix, by the pre-stated principle** (the first lap after a red-flag restart is excluded like race lap 1): the restart rule ignores lap 1. Lap 1's timestamps are not repaired.
  - **Counts in 2023–2024** (they replace the earlier "97 in 4 races"):
    - 148 restart laps at 9 restarts in 7 races; 35 change reason;
    - **16 clean laps newly excluded, all at Japan lap 3**; the other 19 were already excluded.
  - **"Real restart lap"** is defined by the fixed rule. Lap times confirm it independently only at Japan, and the pit lane only at Monaco.
  - **Where the 16 laps entered:**
    - origins: 1 eligible B0 set and 2 eligible μ-fallback sets; origin 9496/77/3 becomes ineligible (3 → 2 clean laps);
    - pit loss: 2 of 970 usable stops;
    - not B1 or B2 history, nor B2 + race updates (all race lap ≥ 6).
  - **D1/D2:** the 2024 checks contained the 16 laps and are not rerun; the decisions rest on the 2023 evidence, which is unchanged.
  - No model, config, metric or lock setting changed.
  - **Expected rerun diff, pre-registered** (written before any stage reruns; any other difference means stop and report):
    - S7: `forecasts_2024.csv` is identical except rows of session 9496. The eligible and scored sets lose exactly origin 9496/77/3. B2 fits are identical.
    - S8: B2 + race forecasts and the update log are identical except session 9496. The update-rate denominator goes 676 → 675.
    - S9: `g` is identical.
    - S10: changes occur only at the two Japan stops (27, in-lap 5; 77, in-lap 6) and in estimates whose pools contain Japan 2024 stops. 2024 usable stops go 518 → 517.
  - **Rerun result:** 16 PASS, 0 FAIL; no change outside the expected diff (comparison script sha256 `b5c1c314ff402360354635e42a03a1f2140ad2ef80a199ade9c035823e45b612`, written and self-tested before stage a).
    - Recomputed on commit `2e55973`, now stage a's head. The guard (`git diff a238588` over the model, data, simulation and config paths, minus the B2 + race allow-list) lists only `src/f1_strategy/data/sql/lap_features.sql`.
    - The B0 and B1 pooled MAE change comes from origin 9496/77/3. In the pre-fix run its MAE at h = 10 was B0 17.05 s, B1 16.38 s, B2 0.98 s and B2 + race 0.98 s (9 target laps). Its B0 level of 115.58 s included the restart lap. Removing it from the pre-fix sums gives the new B0 and B1 values.

    | | Before | After |
    |---|---|---|
    | Pooled MAE, h = 5 / 10 / 15: B0 | 1.499 / 1.424 / 1.410 | 1.468 / 1.395 / 1.381 |
    | B1 | 1.307 / 1.406 / 1.420 | 1.277 / 1.378 / 1.392 |
    | B2 | 0.709 / 0.660 / 0.637 | 0.708 / 0.660 / 0.637 |
    | B2 + race | 0.672 / 0.624 / 0.606 | 0.670 / 0.624 / 0.606 |
    | Paired B2 − B1, h = 10 (90 % interval) | −0.746 (−0.818 to −0.673) | −0.719 (−0.784 to −0.653) |
    | Paired B2 + race − B2, h = 10 (90 % interval) | −0.036 (−0.074 to +0.002) | −0.036 (−0.074 to +0.002) |
    | D19 max SD | 0.046 | 0.039 |
    | Eligible 2024 origins (all races) / common-set origins | 676 / 604 | 675 / 603 |
    | Common-set target laps | 7,423 | 7,409 |
    | S8 origins with any update | 335 of 676 | 335 of 675 |
    | Pit-loss MAE: same circuit (15 races) / global (5 races) | 0.775 / 3.166 | 0.770 / 3.157 |
    | Usable stops, 2023 + 2024 | 970 (452 + 518) | 969 (452 + 517) |

- **Second M3 erratum, after M6-S3: pit passages without a tyre change ([`data_quality.md`](data_quality.md#erratum-pit-passages-without-a-tyre-change)).**
  - **Provenance:** found by the S3 detector (D28), a search over forecast errors (Qatar 2024, 9655/44/4: B2 and B2 + race top 10, one B2 lap above 5 s). Admitted under D28 on independent evidence: stint ages, pit records and race control.
  - **Fix, by principle** (a stint is a tyre set): in races, an OpenF1 stint on the previous stint's compound whose tyre age continues it exactly is not a stint boundary and not a tyre stop; the passage laps stay pit laps. Ages 1–2 laps off a continuation stay boundaries (36 race stints, recorded in `data_quality.md`). No availability time in any table is earlier than before.
  - **Counts:** 123 continuations (75 in 2023, 48 in 2024); 120 stops become `tyre_change = false`; race stints 2,631 → 2,508; 247 Melbourne 2023 laps change tyre age by one lap (214 clean).
  - **Settings:** D23 stays at 0.0230 s (frozen by D21); the rerun's B2 MAE is recorded beside it and the floor is not recomputed. No model, config value, metric or lock setting changes. The M5 runner's change guard allows the M6 config sections and `config/m6_locks.toml`, which no M5 stage reads.
  - **M6 records:** the s2 and s3 records and outputs move to `reports/m6_models/superseded/` with a `change_log.json` entry (D46), and both stages rerun. The M6 lock commits are constants in `src/f1_strategy/m6_locks.py`, not values in `config/m6_locks.toml`; re-pinning changes that guard module and is listed in the S5 report.
  - **D1/D2:** rules unchanged on the corrected tables (reference age 6 in 2023, 3 in 2024; first training lap 6 in both); the 2023 excesses quoted in D1 and D2 move by at most 0.02 s (k ≥ 2 new sets, stint lap 4: +0.053 → +0.063 s; stint 1, laps 4–5: +0.112 / +0.088 → +0.120 / +0.105 s); median per-race `g` unchanged. The notebooks are not rerun.
  - **Expected rerun diff, pre-registered** (written before any stage reruns; keys are session, driver and stint start lap, since stint numbers count sets; any other difference means stop and report):
    1. **Canonical tables** equal the rebuilt development DB: the 120 stops above are the only `pit_stops` rows whose `tyre_change` changes, no lap changes `base_reason`, and `tyre_age` changes only on the 247 Melbourne 2023 laps.
    2. **Origins** (2023–2024, all races): 1,537 → 1,433, none added; eligible 2023 660 → 640, 2024 675 → 635. On every retained origin `eligible`, `b0`, `b0_n`, `n_clean_before`, `n_mu_laps`, `mu_fallback` and `late_origin` are identical; `new_set` and `tyre_age_at_start` change only at Melbourne 2023 drivers 20, 55 and 63 from lap 8 (age 1 → 0); `own_laps` changes only at Melbourne 2023 (24 from lap 55, 31 from 56, 55 from 56 and 58, 77 from 54).
    3. **Targets:** 16,159 → 15,826 target laps, none new; 255 laps keep their lap and change stint lap (to the set's head).
    4. **S7 forecasts:** `B0` identical on every retained origin; observed values and target laps identical on every retained origin except the set heads listed in 5. `B1`, `B2`, `unsupported` and `b1_capped` may change on any origin: every 2024 history holds the Melbourne 2023 ages, and A_max(C2) is 45 instead of 46 in every 2024 window (no other C-code changes; the test pinning N1 records it).
    5. **Common set:** 603 → 603 − 19 + k. Leaving (163 target rows): 9507/20/32, 9515/23/24, 9655/{1, 4, 10, 14, 16, 20, 23, 24, 55, 63, 81}/38, 9655/4/46, 9655/44/{37, 48}, 9655/77/37, 9662/30/{25, 30}. Entering, if all models are finite: at most these 14 heads, k ≤ 14: 9507/20/29, 9655/{1, 4, 10, 16, 23, 24, 63, 77}/36, 9655/14/37, 9655/{44, 55, 81}/35, 9662/30/24. Every other common-set origin stays. Common-set target rows: 7,246 plus those of the entering heads (at most 115).
    6. **S8 (B2 + race):** forecasts and updates may change on any origin (the history above; the g rule's drivers with ≥ 2 stints, 3 fewer in every 2024 history, and in the affected races). All-eligible origins 675 → 635; the 22 non-dry origins (race 9558) are unchanged.
    7. **S9:** `g` may change (B2 fits).
    8. **S10 (pit loss):** every stop's loss is identical except: 2024 usable stops leaving, 9515/23/23 (35.88 s), 9655/4/45 (33.49 s) and 9655/44/47 (21.88 s); stops becoming usable, 9644/31/12 (31.10 s) and 9662/30/23 (30.44 s); unusable stops leaving, 7953/31/15 (2023), 9496/24/11, 9644/31/11, 9662/30/24 and 9662/30/29. Usable stops 2023 452 (unchanged), 2024 517 → 516. Estimates and errors change only at Imola, Las Vegas, Qatar and Abu Dhabi 2024 (own medians) and for estimates whose pools contain these races' stops.
    9. **Restart-lap erratum identities** hold: 9496/77 from lap 7 is ineligible and 9496/77 from lap 23 is eligible.
  - **Rerun result:** 8 of 9 items PASS; **item 1 FAIL: pre-registered 247, observed 245** Melbourne 2023 laps with a changed tyre age. The pre-registered text above stays as written.
    - **Verified cause:** the expected value was taken from the dry run, which gave a stint and a tyre age to two `no_timing` laps (Melbourne 2023: driver 20 lap 53, driver 63 lap 18, each driver's last lap); the implemented fix ends each set with its last OpenF1 stint and leaves both laps without a stint, as before the fix. This was found in step 2 of the erratum but not carried into the expected diff. The 247 expected and 245 observed laps differ by exactly these two laps.
    - **No model input is affected:** both laps have no duration and are never available; their `laps_clean` rows are identical to the pre-fix rows; they are in no T1 target set, no origin's own laps (B0, B1, B2), no B2 history, no outlier reference, and no pit-loss stop or reference window.
    - Recomputed on commit `94f896a`, now stage a's head, with every locked setting unchanged. Comparison script sha256 `ab67b5393dcd3d525ae8b18cb3200a440a189c548b733b16287da4afc1a33668`, written and self-tested (pre-fix outputs against themselves: zero changes) before stage a.
    - **New B2 MAE at h = 10: 0.6603 s.** D23 stays 0.0230 s; recomputing gives the same value, recorded only.

    | | Before | After |
    |---|---|---|
    | Pooled MAE, h = 5 / 10 / 15: B0 | 1.468 / 1.395 / 1.381 | 1.472 / 1.400 / 1.384 |
    | B1 | 1.277 / 1.378 / 1.392 | 1.277 / 1.380 / 1.393 |
    | B2 | 0.708 / 0.660 / 0.637 | 0.708 / 0.660 / 0.636 |
    | B2 + race | 0.670 / 0.624 / 0.606 | 0.670 / 0.623 / 0.600 |
    | Paired B2 − B1, h = 10 (90 % interval) | −0.719 (−0.784 to −0.653) | −0.720 (−0.785 to −0.654) |
    | Paired B1 − B0, h = 10 (90 % interval) | −0.017 (−0.080 to +0.046) | −0.020 (−0.083 to +0.043) |
    | Paired B2 + race − B2, h = 10 (90 % interval) | −0.036 (−0.074 to +0.002) | −0.038 (−0.076 to +0.001) |
    | D19 max SD | 0.039 | 0.039 |
    | Eligible 2024 origins (all races) / common-set origins | 675 / 603 | 635 / 598 |
    | Common-set target laps | 7,409 | 7,355 |
    | S8 origins with any update | 335 of 675 | 330 of 635 |
    | Post-stop mean error, B2 / B2 + race | +0.285 / +0.173 | +0.288 / +0.175 |
    | Pit-loss MAE: same circuit (15 races) / global (5 races) | 0.770 / 3.157 | 0.776 / 3.155 |
    | Usable stops, 2023 + 2024 | 969 (452 + 517) | 968 (452 + 516) |

- **Non-dry origins in the S8 grid.** The S8 grid includes 22 eligible origins of one non-dry 2024 race (676 = 654 + 22 before the fix). Check whether they enter the update-rate denominator or any scored S8 figure.
- **Extreme per-origin errors.** Add a diagnostic that lists origins with extreme per-origin error. It is a data-quality detector only: no exclusion and no metric change. Specify it before any M6 comparison.
- **B2 + race is borderline.** The paired B2 + race − B2 MAE difference has a 90 % interval that touches 0 at every horizon (−0.035 to −0.038 s; upper bounds +0.001 to +0.006 s; before the tyre-passage erratum −0.031 to −0.037 s and +0.002 to +0.010 s). Its verdict is taken under D9 with that interval.
- **Non-inferiority is underpowered** (D19): the paired B2 − B1 SD is 0.039 s, against 0.004 s needed for the 0.01 s margin. Every non-inferiority result carries the label and reports its comparison's own SD.
- **Post-stop level error is still positive:** +0.17 s for B2 + race (+0.29 s for B2). This is the target of F1 and the GAM age term. (GAM not admitted: D47)
- **Early origins almost never update:** 2 of the 160 dry eligible origins starting at laps 1–15 get any update (M6-S2, after the tyre-passage erratum; 2 of 162 before it, and the 163 recorded in M5 included 1 non-dry origin, which gets none). There, pre-race information is the only route to race-specific parameters.
- **Team degradation:** check team-level degradation before fixing F3.

**M7**
- **Support:** the strategy layer uses support computed on the model's history sample (Notes for M7).
- **Tyre management** biases model-implied comparisons towards fewer stops (E1).
- **Long stints:** a descriptive check beyond stint lap 15 (Notes for M7).
- **In-race decisions:** whether race-updated parameters (D18) are used for them.
- **Pit loss is unsupported** (global median) at 5 of the 24 2024 events. Its errors there are the largest: Imola −5.3 s (no earlier edition) and Singapore −7.1 s (21 of the 25 tyre stops of 2023 were under SC/VSC or red flag, and none of the rest was usable). The green-flag rule leaves the least history at circuits prone to neutralisations.
- **Structural pit-loss estimate known before the race** (provenance: idea after viewing the S10 2024 results).
  - Form: loss ≈ a + b × (pit-lane length / pit speed limit), calibrated on earlier races, optionally plus team stationary time.
  - It needs a reference table of pit-lane length and speed limit per circuit, with source and availability date.
  - Main purpose: circuits without same-circuit history (5 in 2024, MAE 3.16 s).
  - It is reported beside D14 on 2024 and tested on 2025.

**M8**
- **B2 convergence robustness** before the holdout freeze (below): **done** in M6-S6 (`f7a0626`, `e714d8b`, record `bc20acd`). The fixed-scale fallback (D4 implementation note) applies only where the D4 iteration does not converge in 100 iterations, and the recomputed S7 forecasts and B2 fits are byte-identical to the pinned M5 outputs.
- **New compounds in 2025:** support, the prior for unsupported compounds, and B2 + race updates on them.

## Known risks before the holdout freeze

- **B2 history fit can fail to converge.**
  - **Mechanism:** the Huber IRLS with the scale re-estimated every iteration (D4) converges linearly, at times very slowly, and can also cycle. `b2.fit_history` stops at 100 iterations and raises.
  - **Where it occurred:**
    - On the generator with per-race shifts at very low noise (0.1 s), the B2 history fit raised.
    - In synthetic B2 + race fits, some cases needed about 300 and about 1,500 iterations.
    - A rank-deficient bootstrap draw (122 laps, rank 5 of 6) cycles with period 2: coefficients move by 4·10⁻⁴ s and the MAD scale by 3·10⁻³ s per step. A higher iteration cap alone therefore does not make the fit robust.
  - **Real data:** every B2 history fit of the first real 2024 run converged.
  - **Required before the freeze:** make the B2 fit robust to slow convergence and to cycles. A test must show that every S7 forecast (`reports/m5_baselines/forecasts_2024.csv`) stays byte-identical.

## Not decided here

The E2 target and abstention handling, the E3 pace adjustment and placebo and the Pirelli collection procedure stay open ([`evaluation.md`](evaluation.md#open-definitions)).
