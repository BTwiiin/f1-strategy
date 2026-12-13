# F1 Tyre Pace and Strategy

## The question

This project forecasts how fast a Formula 1 driver will lap on a new set of tyres over the next laps of a dry race. It then uses those forecasts to compare a one-stop race with a two-stop race for a single car.

## Results in brief

- **Pace forecast:** B2 (a structural model; the forecast is made before the stint starts) misses by 0.60 s on average over the first 10 laps on the untouched 2025 holdout (0.66 s on 2024), about half the naive baseline B0 (1.31 / 1.40 s).
- **More complex models:** a GAM and gradient boosting with traffic, temperature, tyre-set and same-weekend features did not beat B2 under the pre-declared rule, on 2024 or 2025.
- **Pit loss:** the same-circuit median misses by 0.73 s (2025) / 0.78 s (2024), about half the naive error (1.49 / 1.54 s).
- **Strategy (model-implied, not causal):** the model leans to one stop, as stated in advance. It agrees with the field's most common stop count in 10 of 14 races in 2025 and 5 of 12 in 2024. The simulator has no safety car, track position or rivals.
- **In-stint forecast:** after the stint's first 3 clean laps, B2 shifted by part of its error on those laps misses by 0.51 s (2024) / 0.49 s (2025), against 0.60 / 0.56 s for B2 from the stint start. It passes the pre-declared rule on 2024 and on post-holdout check #1 (2025). After 5 clean laps it shows no gain over the naive mean of the last 3 laps.
- **Details:** [Results (2024 development)](#results-2024-development), [Results (2025 holdout)](#results-2025-holdout) and [In-stint forecast](#in-stint-forecast).

![B2 forecasts against actual laps for three stints of the 2024 United States GP](reports/race_9617.png)

*B2 forecasts (line) against actual laps (points), United States GP 2024 (session 9617). Stints chosen by a fixed rule: among stints with at least 10 target laps, the lowest, median and highest B2 MAE at stint laps ≤ 10 (ties: lowest driver number). From [`reports/race_9617.csv`](reports/race_9617.csv).*

## Data

- **Source:** public timing data from [OpenF1](https://openf1.org) for the 2023–2025 seasons, stored in DuckDB.
- **Cleaning:** only normal racing laps are used. Laps behind the safety car, pit laps, first laps, wet laps, laps with timing problems and clear outliers are excluded. Every excluded lap keeps the reason it was dropped.
- **No look-ahead:** each record gets the time it became known on track. A forecast uses only records known before the moment it is made.
- **Holdout:** 2025 was downloaded but sealed: no code could read it until the final, one-time test. All model choices use 2023 (history) and 2024 (development). It stayed sealed until the freeze tag `freeze-m7` (d829c47), then was opened once ([Results (2025 holdout)](#results-2025-holdout)).

## Approach

A forecast starts when a driver leaves the pits on a new set of tyres. It covers the laps of that stint (one run on one tyre set). Models range from simple to complex. A new model replaces B2 only if its paired MAE difference against B2 over the first 10 laps has a 90 % interval entirely below zero ([`docs/protocol_change.md`](docs/protocol_change.md)):

- **B0** repeats the average of the driver's last three clean laps.
- **B1** adjusts B0 with historical averages for the tyre compound and tyre age.
- **B2** is a structural model: a pace level for each driver in each race, plus terms for the compound, tyre wear and a shared pace trend over the race (for example, from fuel burning off).
- **GAM** (a regression with smooth curves) and **GBM** (gradient-boosted trees with LightGBM that correct B2's errors) were tested and did not beat B2. The GBM code was removed afterwards; its results stay in [`reports/model_comparison_2024.md`](reports/model_comparison_2024.md).

Testing is walk-forward: each 2024 race is forecast using only what was known at that point.

## Results (2024 development)

All numbers are for 2024, on one shared set of 7355 laps from 598 forecast points (stints) in 21 dry races. MAE (mean absolute error) is the average gap between the forecast and the real lap time, in seconds, over the first 10 laps of each stint. The difference is the model's MAE minus B2's, so a negative value means the model is more accurate than B2. Its 90 % interval comes from resampling whole races.

| Model | MAE, first 10 laps | Difference vs. B2 (90 % interval) |
|---|---|---|
| B0 | 1.4002 s | +0.7398 s (+0.6427 to +0.8369) |
| B1 | 1.3798 s | +0.7195 s (+0.6537 to +0.7853) |
| B2 | 0.6603 s | — |
| GAM | 0.6360 s | −0.0244 s (−0.0503 to +0.0015) |
| GBM | 0.6597 s | −0.0006 s (−0.0144 to +0.0133) |
| GBM + F1 (tyre-set history) | 0.6627 s | +0.0024 s (−0.0098 to +0.0146) |
| GBM + F4 (track temperature) | 0.6595 s | −0.0009 s (−0.0145 to +0.0128) |
| GBM + F5 (traffic) | 0.6624 s | +0.0020 s (−0.0089 to +0.0130) |
| GBM + F6 (same-weekend pace) | 0.6683 s | +0.0080 s (−0.0029 to +0.0190) |
| GBM + all four groups | 0.6620 s | +0.0017 s (−0.0106 to +0.0140) |

- **Rule:** a model beats B2 if its interval lies entirely below zero. Among those, the lowest MAE wins. The rule was written down before any GAM or GBM result.
- **B2** remains the model to beat: no other model passes the rule.
- **GAM:** ahead of B2 at every horizon (5, 10 and 15 laps), but its interval just touches zero. It did not beat B2 on 2025 either ([Results (2025 holdout)](#results-2025-holdout)).
- **GBM:** no gain over B2, and none of the feature groups helped.
- **Read more:** [`reports/model_comparison_2024.md`](reports/model_comparison_2024.md) has the full comparison, and [`docs/protocol_change.md`](docs/protocol_change.md) has the rule and the 2025 plan.
- **Pit loss** (time lost to a pit stop under green flag): on the 15 races with earlier stops at the same circuit, the estimate misses the race's real loss by 0.78 s on average, against 1.54 s for a naive estimate (the median of all earlier stops). The other 5 races have no same-circuit history and use that median, which misses by 3.16 s. One dry race (9655) is not scored because it has only 2 usable stops of its own, so 15 + 5 = 20 of the 21 races are scored ([`reports/m5_baselines.md`](reports/m5_baselines.md), S10).

### Strategy (2024)

- **What it is:** for each of the 21 dry 2024 races, B2 and the pit-loss estimate compare the best one-stop plan with the best two-stop plan for one car. The comparison is model-implied, not causal, and no plan is claimed to be optimal. The rule is in [`docs/protocol_change.md`](docs/protocol_change.md), the results in [`reports/strategy_2024.md`](reports/strategy_2024.md).
- **Calls:** 13 races one stop, 1 race two stops, 7 races too close.
- **Leaning to one stop:** the model leans to one stop, as stated in advance. In the races called one stop, two stops would pay only if a stop cost about 10–17 s (the break-even), against estimated stop costs of 18–28 s.
- **Field check:** descriptive and confounded. The model agrees with the field's most common stop count in 5 of 12 races with a clear call and a clear field mode. In every disagreement but one, the model calls one stop where most of the field stopped twice.
- **Monaco (9523):** this is the other disagreement. It counts only because tyre changes under the lap-1 red flag are not recorded as stops, so its field mode reads 0; without Monaco the agreement is 5 of 11. Monaco's own two-stop call also ignores track position, which the simulator does not model.
- **Support limit:** in 7 races a best plan ends a C5 stint at the largest C5 tyre age seen in the history. There, that limit, not the model, shapes the plan.

## Results (2025 holdout)

The 2025 holdout was opened once, from the freeze tag `freeze-m7` (d829c47); any later evaluation on 2025 is no longer a holdout result.

- **Model comparison** ([`reports/model_comparison_2025.md`](reports/model_comparison_2025.md)): one shared set of 6,967 laps from 567 forecast points in 21 dry races. MAE over the first 10 laps: B0 1.3068 s, B1 1.2492 s, B2 0.6004 s, GAM 0.5939 s. GAM − B2 = −0.0065 s (−0.0254 to +0.0123), so B2 stays by the rule; in 2024 the GAM gap was −0.0244 s (−0.0503 to +0.0015). All models had a lower MAE than in 2024.
- **Strategy** ([`reports/strategy_2025.md`](reports/strategy_2025.md)): 15 races one stop, 0 two stops, 4 too close, 2 no comparison. The two without a comparison are Monaco (9979), where the rules require at least two stops, and Qatar (9850), where the 25-lap cap per tyre set leaves no one-stop plan. The model agrees with the field's most common stop count in 10 of 14 races (0.71); in 2024 it was 5 of 12. The model again leans to one stop, as stated in advance; the four disagreements are races where the field's most common stop count was 2 or 3. As in 2024, the comparison is model-implied and the field check is confounded.
- **Pit loss** (descriptive, [`reports/pit_loss_2025.md`](reports/pit_loss_2025.md)): the same-circuit estimate misses by 0.73 s on average over 19 races (2024: 0.78 s over 15), against 1.49 s for the naive estimate. The largest error is Singapore (9896), +5.94 s: the estimate is the 2024 median, 29.67 s, against 23.72 s for the race's own stops. The cause was not checked in the data.

## In-stint forecast

After the third clean lap of a stint is known, the forecast for the stint's later laps (up to stint lap 15) is B2 from the stint start plus w₃ = 0.3845 times B2's mean error on those three laps. The weight was fixed from 2023 before any 2024 result. It must beat both B2 and the naive mean of the last 3 clean laps, each with a 90 % race-cluster interval entirely below 0 ([`docs/protocol_change.md`](docs/protocol_change.md), "In-stint forecast").

- **2024** ([`reports/instint_2024.md`](reports/instint_2024.md); 5,594 laps, 577 origins, 21 races): shift − B2 = −0.0963 s (−0.1300 to −0.0626); shift − naive = −0.0826 s (−0.1260 to −0.0392). Passes.
- **2025, post-holdout check #1** ([`reports/instint_2025.md`](reports/instint_2025.md); 5,278 laps, 555 origins, 21 races): shift − B2 = −0.0685 s (−0.0957 to −0.0412); shift − naive = −0.0868 s (−0.1105 to −0.0631). Passes.
- **Log:** every post-holdout check is listed in [`docs/protocol_change.md`](docs/protocol_change.md#post-holdout-checks-on-2025).

## How the results are kept honest

- **Rules first:** the model comparison rule, the strategy rule and the 2025 plan were written down before the results they judge.
- **No look-ahead:** leakage tests must pass.
- **Holdout:** 2025 stayed sealed until the freeze tag `freeze-m7` (d829c47), then was opened once ([Results (2025 holdout)](#results-2025-holdout)).
- **Post-holdout checks:** any later run on 2025 is a numbered post-holdout check, run once from its own tag and logged with failures included ([`docs/protocol_change.md`](docs/protocol_change.md#post-holdout-checks-on-2025)).
- **History:** an earlier, heavier protocol (a decision log, hash locks and synthetic gates) stays in the repository as history. It was simplified, and [`docs/protocol_change.md`](docs/protocol_change.md) gives the reasons.

Two data errors were found after results existed:
- a standing restart after a red flag was counted as a clean lap;
- a pit stop without a tyre change split one stint in two.

The first was found after the forecast results were in, the second while inspecting the largest forecast errors. Each was fixed by a general data rule and accepted on evidence independent of the forecasts (lap times and the pit lane for the first; pit records and race control for the second), and every forecast result was recomputed. The expected change in results was written down before each rerun. Where one expected count did not match, the mismatch and its cause are recorded beside the original text. The old and new numbers both stay in the repository.

## What is next

- The core milestones M1–M9 are done. What remains are the optional extensions listed in [`MVP_roadmap.md`](MVP_roadmap.md#extensions).

**Limitations:**
- Only dry races are covered, and only one car's plan is chosen. The simulator does not model rivals, overtaking or safety-car strategy.
- Teams choose when to pit and which tyre to fit, so pit stops are not experiments. Good forecasts do not make a strategy comparison causal, and no plan is claimed to be optimal.
- Strategy rankings come from the model. Real races can check only parts of them.
- 21 scored races give wide intervals, so small real gains may go undetected.

## Where to read more

- [`docs/scope.md`](docs/scope.md), [`docs/forecasting.md`](docs/forecasting.md), [`docs/evaluation.md`](docs/evaluation.md): purpose, data, forecasting tasks, model ladder, splits and evaluation rules.
- [`docs/protocol_change.md`](docs/protocol_change.md): the current rules (model comparison, strategy comparison and the 2025 plan).
- [`docs/modelling_plan.md`](docs/modelling_plan.md): the history of earlier decisions, with their evidence.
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

The CLI (`uv run f1-strategy <command> --help`):

```bash
uv run f1-strategy ingest --role dev                      # cache OpenF1 responses in data/raw/dev
uv run f1-strategy build --role dev                       # rebuild data/dev.duckdb from the raw cache
uv run f1-strategy season --season 2024 [--out DIR]       # model comparison, strategy, pit loss
uv run f1-strategy race --session-key 9617 [--out DIR]    # one development race: reports/race_9617.*
uv run python scripts/plot_race.py                        # README figure from reports/race_9617.csv
uv run f1-strategy stint --session-key K --driver D --from-lap L --compound C [--tyre-age A] [--laps N] [--after-clean-laps 3]
uv run python scripts/b2_error_band.py                    # the stint tool's band: reports/b2_error_quantiles_2024.csv
uv run python scripts/instint_error_band.py               # its in-stint band: reports/instint_error_quantiles_2024.csv
uv run f1-strategy instint --season 2024 [--out DIR]      # in-stint forecast comparison
```

### Stint forecast tool

`f1-strategy stint` prints, as JSON, B2's lap-time forecast for one driver from a start lap on a given tyre. It is meant to be called by an LLM agent or a script. It covers 2024 races only.

- **Origin:** `--from-lap L` is the first lap of the stint (the out-lap). `--compound` takes `SOFT`, `MEDIUM`, `HARD` or a nominated C-code; `--tyre-age` defaults to 0 (a new set); `--laps` defaults to 15 or to the race end. If the driver really started a stint at lap L on that tyre, the origin is `observed`; otherwise it is `hypothetical` ("if the driver had pitted onto C before lap L").
- **Checkpoint:** B2's parameters are fitted on the history known at the race start, as in the walk-forward evaluation. The driver's level uses the driver's clean laps known at the start of lap L. For an observed origin, the forecast equals the evaluated one bit for bit.
- **Band:** the 5 % and 95 % quantiles of B2's error by stint lap on the 2024 scored set, for stint laps 2–15 only. The 2024 median error is +0.1 to +0.3 s by stint lap (B2 forecasts slightly slow on average), so the band is not centred on the forecast; this is not corrected, by design.
- **Out-lap:** stint lap 1 has `"forecast": null` and a `note`: it includes pit-lane time, and B2 is not evaluated there.
- **In-stint mode:** `--after-clean-laps 3` (observed origins only) gives the [in-stint forecast](#in-stint-forecast). The checkpoint becomes t₃, the first time 3 clean laps of the stint are known. The output covers the stint laps after s₃, the stint lap of the third clean lap, up to `--laps` (still counted from the stint start). `basis.in_stint` gives t₃, s₃, the laps used, their mean B2 residual and w₃. The band is the 5 % and 95 % quantiles of the in-stint forecast's 2024 error by stint lap. Only k = 3 passed the rule, so other values are refused.
- **Refusals:** a refusal exits with code 2 and gives a reason instead of a number: `not_a_development_race`, `not_dry_compound`, `wet_race`, `unknown_driver`, `not_running`, `beyond_race`, `no_b2_fit`, `no_compound_value`, `beyond_history_age` (beyond the largest tyre age of the C-code in the history), `no_driver_level`; in in-stint mode also `in_stint_k_not_adopted`, `in_stint_needs_observed_origin` and `no_in_stint_checkpoint` (fewer than 3 clean laps of the stint known by stint lap 12).

```text
{"status": "ok", "model": "B2", "commit": "<sha>", "dirty": false,
 "race":   {"session_key", "season", "meeting", "circuit", "race_laps"},
 "origin": {"driver", "from_lap", "compound", "compound_code", "tyre_age_at_start",
            "kind": "observed | hypothetical", "checkpoint", "parameters_as_of"},
 "laps":   [{"stint_lap": 1, ..., "forecast": null, "note": "out-lap: ..."},
            {"stint_lap", "lap_number", "tyre_age", "forecast", "band_low", "band_high"}, ...],
 "band":   {"level": 0.9, "rule", "source", "max_stint_lap": 15},
 "basis":  {"history_races", "history_laps", "compound_value": "fitted | prior", "delta", "d", "g",
            "max_history_age", "a_max", "own_laps_used", "mu", "mu_fallback",
            "same_circuit_races_in_history"},
 "caveats": ["..."]}
{"status": "refused", "reason": "<code>", "message": "..."}
```

Example: driver 1's real stop at the 2024 United States GP (session 9617), onto new hard tyres (C2) from lap 26:

```bash
uv run f1-strategy stint --session-key 9617 --driver 1 --from-lap 26 --compound HARD
```

gives `"kind": "observed"` and, for example, stint lap 10 (race lap 35): forecast 98.818 s, band 97.503–100.108 s.

Manual reproducibility check of the race report (development data only, never `data/raw/holdout`):

```bash
git clone <repo> /tmp/f1-check && cd /tmp/f1-check
cp -R <original>/data/raw/dev data/raw/dev    # the raw cache
uv sync --locked
uv run f1-strategy build --role dev           # prints table digests (see below)
uv run f1-strategy race --session-key 9617 --out /tmp/f1-out
cmp /tmp/f1-out/race_9617.md reports/race_9617.md && cmp /tmp/f1-out/race_9617.csv reports/race_9617.csv
```

Compare the digests of the derived tables only (all but `raw_*`) with those of the original build: the `raw_*` tables store each file's absolute path, so their digests always differ between clones.
