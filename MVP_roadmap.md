# Roadmap: F1 tyre-pace forecasting and strategy

## Research questions

1. **Predictive (primary).** How accurately can post-stop stint lap times be forecast 5, 10 and 15 laps ahead for future races? Which model classes and information groups beat persistence and structural baselines under walk-forward evaluation?
2. **Pre-race.** How well can within-stint profiles by compound be predicted before the race?
3. **Model-implied strategy.** How do the strategy rankings implied by the validated models differ from the structural baseline? How robust are they to model class, parameter uncertainty and common-trend sensitivity?
4. **Verifiable outcomes.** What can executed-plan prediction, within-race comparison and reference agreement verify, and what remains unverifiable?

## How the documents divide the work

- **This roadmap:** milestones and acceptance criteria only.
- **Definitions:** [`docs/scope.md`](docs/scope.md), [`docs/forecasting.md`](docs/forecasting.md) and [`docs/evaluation.md`](docs/evaluation.md).
- **Values:** `config/`.

Complexity is added only when development validation shows it is needed.

## Milestones

### M0. Evaluation contract (done; revised before M2)

**Deliverables:**
- Contract documents.
- Versioned TOML configuration.
- Package skeleton.
- CI (ruff, pytest).

**Acceptance:** the contract, including the revision, is committed before any data is ingested.

### M1. Synthetic core (done)

**Deliverables:**
- A lookup-table parameter interface aligned by bootstrap sample.
- Plan enumeration from event rules.
- A deterministic simulator.
- Support labels.
- A synthetic generator with cliff and tyre-management variants.
- The identifiability demonstration.

This is the mathematical baseline. The generator is reused for E1 in M5–M6.

### M2. OpenF1 ingestion (done)

**Deliverables:**
- **Client:** raw JSON cache and request manifest; rate limits, retries, resumable.
- **Endpoints:** for each race, qualifying and practice session of a Grand Prix weekend: `drivers`, `laps`, `stints`, `pit`, `race_control`, `weather`. Races also get `intervals`, `position` and `session_result`. Qualifying also gets `starting_grid` and `session_result`.
- **Rebuild:** an offline, deterministic DuckDB rebuild with `raw_*` tables and typed `stg_*` views that carry `available_at`.
- **Access layer** with two roles:
  - development: 2023–2024 only;
  - holdout: history plus the 2025 records available before each checkpoint, executable only from the frozen commit.
- **Sealed 2025 download:** not parsed, built or inspected before M8.

**Acceptance:**
- The pipeline is validated on one 2024 weekend before the full download.
- The rebuild is offline and deterministic.
- Resume and caching work.
- A coverage report exists per session and endpoint.
- Tests show:
  - development code cannot read 2025;
  - `as_of` hides records after the checkpoint;
  - rewriting future rows does not change earlier views.

### M3. Canonical laps and coverage (done)

**Deliverables:**
- **Typed tables:** for laps, stints, pit stops and track status.
- **Reference tables:** `ref_tyre_nomination`, `ref_event_rules` and `ref_circuit`.
- **`laps_clean`:**
  - per-lap weather, gap ahead and position, as observed;
  - tyre age;
  - flags;
  - one primary exclusion reason.
- **Data tests.**
- **Coverage diagnostics** on 2023–2024.

**Acceptance:**
- Every excluded lap has a reason.
- Coverage is reported by race, driver and compound.

### M4. Exploratory analysis (2023–2024 only) (done)

**Deliverables:**
- **Topics:**
  - race-phase and tyre-age patterns;
  - post-stop level changes;
  - weather;
  - traffic;
  - driver and team effects;
  - practice and qualifying signals;
  - data support;
  - reliability of `tyre_age_at_start`;
  - the stint-order experiment on synthetic data under the shared-intercept model.
- **Notebooks** that call package functions.
- **`docs/modelling_plan.md`:** resolves the definitions deferred to M4 ([`docs/evaluation.md`](docs/evaluation.md#open-definitions)).

**Acceptance:**
- Every deferred decision cites evidence from the analysis.
- Every M3 limitation listed in [`docs/data_quality.md`](docs/data_quality.md#limitations-carried-into-m4) is resolved or explicitly accepted.
- `modelling_plan.md` is committed before any model-comparison result is computed.
- All reads go through the development access layer.

### M5. Forecasting harness and baselines (done)

**Deliverables:**
- The T1 origin table with features as of `t0`.
- A walk-forward harness.
- Baselines B0, B1 and B2.
- The pit-loss estimator.
- The estimate of `g`, reported against the fuel reference.
- E1 recovery of B2 on the generator.

**Acceptance:**
- P1 metrics, with coverage and the censoring diagnostic, are reported for 2024.
  - Met in [`reports/m5_baselines.md`](reports/m5_baselines.md): coverage in section b, the metrics and censoring diagnostic in section d (B0–B2) and S8 (B2 + race).
- Leakage tests cover every feature.
  - Met by L1–L11, all implemented ([`docs/evaluation.md`](docs/evaluation.md), leakage tests table).
  - Every origin-table column (L1), every rung (L2, L6) and the pit-loss estimate (L10) are covered. M5 builds no feature group as a model; the F1 inputs are origin-table columns.

### M6. Model comparison (done)

Run under the simplified protocol in [`docs/protocol_change.md`](docs/protocol_change.md) after the pre-registered synthetic gates stopped the GAM and the GBM.

**Deliverables:** GAM and GBM against B2 on the 2024 walk-forward, with the comparison rule written before any result.

**Result:** no model beats B2, so B2 stays ([`reports/model_comparison_2024.md`](reports/model_comparison_2024.md)).

### M7. Strategy on 2024 and code freeze (done)

**Deliverables:**
- One-stop against two-stop comparison for each dry 2024 race, with B2 and the pit-loss estimate (done: [`reports/strategy_2024.md`](reports/strategy_2024.md)).
- Removal of unused code, then a code freeze tag.

**Result:** freeze tag `freeze-m7` at d829c47.

**Acceptance:** the freeze tag exists before 2025 is read.

### M8. Holdout (done)

**Deliverables:** one run on 2025 from the frozen commit, exactly as declared in [`docs/protocol_change.md`](docs/protocol_change.md), "2025 holdout plan". There is no Pirelli comparison, no static benchmark and no same-race reference run.

**Result:** [README, "Results (2025 holdout)"](README.md#results-2025-holdout).

**Acceptance:** results are reported once, as they come.

### M9. Command-line tool and report (done)

**Deliverables:**
- A command-line tool for the pipeline, forecasts and the strategy comparison.
- One reproducible report for a single race.

**Result:** `f1-strategy season` and `f1-strategy race`; [`reports/race_9617.md`](reports/race_9617.md) reproduced byte for byte from a fresh clone and the dev raw cache.

**Acceptance:** a clean checkout reproduces the report from the raw cache.

## Extensions

Each is considered only after the core milestones:
- a Bayesian hierarchical model;
- an SC/VSC hazard in the Monte Carlo;
- a track-position penalty per stop;
- a circuit-group fallback level;
- schema-drift checks;
- an out-of-distribution test on 2026.
