# F1 Tyre Pace and Strategy

## The question

This project forecasts how fast a Formula 1 driver will lap on a new set of tyres over the next laps of a dry race. It then uses those forecasts to compare a one-stop race with a two-stop race for a single car.

## Data

- **Source:** public timing data from [OpenF1](https://openf1.org) for the 2023–2025 seasons, stored in DuckDB.
- **Cleaning:** only normal racing laps are used. Laps behind the safety car, pit laps, first laps, wet laps, laps with timing problems and clear outliers are excluded. Every excluded lap keeps the reason it was dropped.
- **No look-ahead:** each record gets the time it became known on track. A forecast uses only records known before the moment it is made.
- **Holdout:** 2025 is downloaded but sealed. No code may read it until the final, one-time test. All model choices use 2023 (history) and 2024 (development).

## Approach

A forecast starts when a driver leaves the pits on a new set of tyres. It covers the laps of that stint (one run on one tyre set). Models form a ladder, from simple to complex. A model is kept only if it beats every simpler model on races it has not seen:

- **B0** repeats the average of the driver's last three clean laps.
- **B1** adjusts B0 with historical averages for the tyre compound and tyre age.
- **B2** is a structural model: a pace level for each driver in each race, plus terms for the compound, tyre wear and a shared pace trend over the race (for example, from fuel burning off).
- **GAM** (a regression with smooth curves) and **GBM** (gradient-boosted trees with LightGBM that correct B2's errors) come next.

Testing is walk-forward: each 2024 race is forecast using only what was known at that point.

## Results so far

All numbers are for 2024, on one shared set of 7355 laps from 598 forecast points (stints) in 21 dry races. MAE (mean absolute error) is the average gap between the forecast and the real lap time, in seconds, over the first 10 laps of each stint.

| Model | MAE, first 10 laps | Gain over the simpler model (90 % interval) | Verdict |
|---|---|---|---|
| B0 | 1.400 s | — | baseline |
| B1 | 1.380 s | vs. B0: 0.020 s (−0.043 to 0.083) | not kept |
| B2 | 0.660 s | vs. B1: 0.719 s (0.654 to 0.785)<br>vs. B0: 0.740 s (0.643 to 0.837) | kept |
| B2 + race | 0.623 s | vs. B2: 0.038 s (−0.001 to 0.076) | not kept |

- **Sources:** MAE from [`reports/m5_baselines.md`](reports/m5_baselines.md); gains, intervals and verdicts from [`reports/m6_models/s5_verdicts.json`](reports/m6_models/s5_verdicts.json).
- **Gain** is the simpler model's MAE minus the more complex model's MAE, so a positive gain means the complex model is more accurate. The reports print the opposite sign (complex minus simpler).
- **B2 + race** is B2 updated with the laps already run in the current race.
- **The 90 % interval** comes from resampling whole races, so it reflects race-to-race variation.
- **Rule for keeping a model:** the gain is at least 0.023 s, and its interval excludes zero. The gain holds in both halves of the season and in at least 60 % of races. The model is not clearly worse at 5 and 15 laps.
- **Why B1 is not kept:** the gain is below 0.023 s, and the interval includes zero. The gain holds in too few races, and B1 cannot be shown to be no worse at 15 laps.
- **Why B2 + race is not kept:** the interval includes zero, and the gain holds in too few races. Both "not kept" verdicts were known in advance from the published intervals.
- **What this means:** B2 is the model the next steps must beat.
- **Caveat:** the "not clearly worse" check is labelled underpowered. With 21 races the intervals are wide, so it rejects good models more often than intended.
- **Pit loss** (time lost to a pit stop under green flag): on the 15 races with earlier stops at the same circuit, the estimate misses the race's real loss by 0.78 s on average, against 1.54 s for a naive estimate (the median of all earlier stops). The other 5 races have no same-circuit history and use that median, which misses by 3.16 s ([`reports/m5_baselines.md`](reports/m5_baselines.md), S10).

## How the results are kept honest

The rules for every verdict were written down and committed before any result they judge. The settings and code that produce a verdict are locked by file hash, and the pipeline refuses to run if a locked file has changed. Two data errors were found after results existed:
- a standing restart after a red flag was counted as a clean lap;
- a pit stop without a tyre change split one stint in two.

The first was found after the forecast results were in, the second while inspecting the largest forecast errors. Each was fixed by a general data rule and accepted on evidence independent of the forecasts (lap times and the pit lane for the first; pit records and race control for the second), and every forecast result was recomputed. The expected change in results was written down before each rerun. Where one expected count did not match, the mismatch and its cause are recorded beside the original text. The old and new numbers both stay in the repository.

## What is next

- **Model comparison (in progress):**
  - GAM and GBM against the baselines;
  - tests of feature groups: tyre-set history, team and driver, weather, traffic, same-weekend sessions;
  - calibrated forecast intervals;
  - a pre-race pace profile;
  - leave-one-circuit-out checks.
- **Strategy:** feed the kept models into the strategy simulator and compare one- and two-stop plans with their uncertainty. Then freeze the code.
- **Holdout:** one run on 2025 from the frozen code, reported once.
- **Tooling:** a command-line tool and one reproducible race report.

**Limitations:**
- Only dry races are covered, and only one car's plan is chosen. The simulator does not model rivals, overtaking or safety-car strategy.
- Teams choose when to pit and which tyre to fit, so pit stops are not experiments. Good forecasts do not make a strategy comparison causal, and no plan is claimed to be optimal.
- Strategy rankings come from the model. Real races can check only parts of them.
- 21 scored races give wide intervals, so small real gains may go undetected.

## Where to read more

- [`docs/scope.md`](docs/scope.md), [`docs/forecasting.md`](docs/forecasting.md), [`docs/evaluation.md`](docs/evaluation.md): purpose, data, forecasting tasks, model ladder, splits and evaluation rules.
- [`docs/modelling_plan.md`](docs/modelling_plan.md): every data-dependent decision with its evidence.
  - The keep rule is D9, made operational by D19 (intervals), D22 (stability), D23 (the 0.023 s floor), D24 (the ladder) and D25 (the underpowered label).
  - The errata are under "Open items after M5".
  - The evidence is in the [`notebooks/`](notebooks).
- [`docs/data_quality.md`](docs/data_quality.md): lap cleaning, known data issues and the recorded errata.
- [`MVP_roadmap.md`](MVP_roadmap.md): milestones and acceptance criteria.
- [`reports/`](reports): M5 baselines and M6 stage outputs.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv run pytest          # tests
uv run pytest -m slow  # slow acceptance tests, skipped by default
uv run ruff check .    # lint
uv run f1-strategy     # CLI entry point
```
