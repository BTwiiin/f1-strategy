# F1 Tyre Pace and Strategy

Forecasting tyre-dependent race pace in dry Formula 1 races from historical [OpenF1](https://openf1.org) data (2023–2025, DuckDB), and using the validated models to compare one-stop and two-stop strategies for a single car.

## Questions

1. How accurately can post-stop stint lap times be forecast 5–15 laps ahead for future races, and which models and information beat persistence and structural baselines?
2. How do the strategy rankings implied by those models differ, and how robust are they to model class, parameter uncertainty and common-trend assumptions?
3. What can observed races actually verify about strategy decisions?

Predictive accuracy, model-implied strategy comparisons and empirically verifiable outcomes are reported separately. Pit timing and compound choice are team decisions, so good forecasts do not make strategy comparisons causal, and no recommended plan is claimed to be optimal.

## Approach

- Structural pace model with a driver-race level shared across stints, extended by a GAM and gradient boosting only where they beat simpler models out of sample.
- Walk-forward evaluation (2023 burn-in, 2024 development), feature-group ablation, calibrated forecast intervals, and a single frozen 2025 holdout behind a cutoff-gated access layer.
- Deterministic strategy simulator with data-support labels, regret-based decision outputs and common-trend sensitivity.

## Status

Done: evaluation contract (M0, revised), synthetic core (M1), OpenF1 ingestion with a cutoff-gated access layer (M2), canonical clean laps and coverage (M3), exploratory analysis of 2023–2024 and the modelling plan (M4), forecasting harness and baselines (M5). Next: model comparison, ablation and uncertainty (M6).

**M5 results** (2024 walk-forward, 2023 as history; [`reports/m5_baselines.md`](reports/m5_baselines.md)). On one common scored set of 7,355 target laps in 21 dry races, the pooled MAE at h = 10 stint laps is:
- B0 (persistence): 1.400 s;
- B1 (compound × tyre-age table): 1.380 s;
- B2 (structural model): 0.660 s;
- B2 + race (B2 updated with the current race's laps): 0.623 s. The paired B2 + race − B2 difference is −0.038 s, with a 90 % race-cluster interval of −0.076 to +0.001 s.

The green-flag pit-loss estimate, scored against each race's own stops, has a mean absolute error of:
- 0.78 s on 15 races with same-circuit history (a global median would give 1.54 s on the same races);
- 3.16 s on the 5 races that fall back to the global median.

These numbers include the restart-lap and tyre-passage errata ([`modelling_plan.md`](docs/modelling_plan.md#open-items-after-m5)).

These are descriptive results; keep or drop decisions are taken in M6.

- [`docs/scope.md`](docs/scope.md), [`docs/forecasting.md`](docs/forecasting.md), [`docs/evaluation.md`](docs/evaluation.md): contract.
- [`docs/modelling_plan.md`](docs/modelling_plan.md): data-dependent modelling decisions, with evidence from the [`notebooks/`](notebooks).
- [`MVP_roadmap.md`](MVP_roadmap.md): milestones and acceptance criteria.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv run pytest          # tests
uv run pytest -m slow  # slow acceptance tests (E1), skipped by default
uv run ruff check .    # lint
uv run f1-strategy     # CLI entry point
```
