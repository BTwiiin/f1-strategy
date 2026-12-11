# Data quality (OpenF1, 2023–2024)

Analysis record for M3. This file lists the issues confirmed on the development data and how the canonical tables handle each one. Classification rules are in [`evaluation.md`](evaluation.md#lap-classification). Counts are for race sessions unless stated otherwise. Current per-race coverage is in `reports/laps_dev.md`.

## Confirmed issues

| Issue | Evidence | Handling |
|---|---|---|
| **Stint start on the in-lap** | In 189 race stint boundaries, OpenF1's `lap_start` is the in-lap, while `is_pit_out_lap` and `pit.lap_number` place the out-lap one lap later. All 189 are at Melbourne, Montreal and Monaco in both seasons; the cause is not established. Everywhere else `lap_start` is the pit-out lap (1,519 boundaries). | The boundary moves to the pit-out lap (`boundary_source = shifted`), and the in-lap returns to the previous set. Without the shift, tyre age would be one lap too high for the rest of each such stint. Wet-tyre detection also uses the canonical start: OpenF1's own stint record would have flagged 32 race laps as wet one lap before the tyre change could be seen. The M2 view `stg_stints` keeps OpenF1's timestamp, so in these races it shows the next stint from the in-lap start (115 forecast origins). Forecasting code reads `stints_clean`. |
| **Unconfirmed boundaries** | 7 race boundaries have no pit-out flag on the stint's first lap or on the lap after it. | Kept at OpenF1's lap (`openf1`) and reported per race. |
| **Zero-length stints** | 28 race stints with `lap_end = lap_start − 1`, at lap 1 or at tyre changes under a red flag. | Dropped. |
| **Non-monotonic stint starts** | Practice sessions, e.g. 2023 Hungary FP1, where 88 stints also have no compound. | A stint ends before the earliest later start. Stints may end up empty (31 across all sessions) but never overlap. |
| **No pit records** | The `pit` endpoint is empty for the first six 2023 races. `stop_duration` is missing in 90% of pit rows, and `lane_duration` equals `pit_duration`. | Stops come from stint boundaries and pit-out laps (`pit_stops.sources`). Only lane durations are kept. |
| **Pit passages recorded as stints** | OpenF1 opens a stint at every pit-lane passage, including passages without a tyre change. 123 race stints (75 in 2023, 48 in 2024) are on the previous stint's compound with a tyre age that continues it exactly over OpenF1's own starts. Race control and the pit records place them at red flags (61), the safety car led through the pit lane (50; Austria 2023 lap 2, Qatar 2024 laps 36–37), a drive-through (1), stop-go penalties (3; 10.8–12.2 s stationary where recorded) and 8 unexplained passages. | A stint is a tyre set: such a stint continues its set ([erratum](#erratum-pit-passages-without-a-tyre-change)). |
| **Stops without a tyre change** | 156 race stops: 120 such passages and 36 pit records or pit-out laps where OpenF1 opened no stint; 89 are outside red flags. `stop_duration` cannot tell them apart: it is missing for every 2023 pit row and 676 of 825 in 2024. | `pit_stops.tyre_change = false`; a continuation's passage has the source `continuation`. Their in-laps and out-laps are still pit laps. |
| **Near-continuing tyre ages** | 36 race stints (31 in 2023, 5 in 2024) on the previous stint's compound have a tyre age 1–2 laps off a continuation. All are at red flags or on laps 1–2, except two at Japan 2023 (driver 11, laps 13–14). | Kept as OpenF1 records them: a new set is not ruled out. |
| **Laps without timing** | 204 race laps have no duration: lap 1 timing gaps, retirement laps, and laps logged after the chequered flag in 16 races. | `no_timing` or `post_finish`. A stint never extends past the first finish after its start. |
| **Inconsistent timing** | Monza 2023 has no lap 51 for 7 drivers, and laps 50–51 have start-to-start gaps 340–410 s longer than their durations. Las Vegas 2024 has 17 laps whose sector sum is 0.5 s off. | `timing_inconsistent`. |
| **Simultaneous lap-1 starts** | Every car's lap 1 has the same start time. | The leader lap goes to the earlier lap end. |
| **Lap 1 restamped after a red flag** | In races with a red-flag restart, OpenF1 stamps lap 1 with the last `SESSION STARTED` for 48 drivers in 6 races: Japan and Monaco 2024 (all 20), São Paulo 2023 (5), Melbourne 2023, Mexico 2023 and São Paulo 2024 (1 each). The first start plus the lap-1 duration equals lap 2's start (±0.001 s), so the stamp is wrong. Elsewhere lap 1 starts exactly at the first `SESSION STARTED`. | Left in place. Lap 1 is excluded anyway (see the erratum below). Its context columns and the availability of stint 1 stay late, which is conservative. |
| **No compound designation** | OpenF1 gives only relative labels (S/M/H, INTERMEDIATE, WET, UNKNOWN, TEST_UNKNOWN). | C-codes come from `config/reference/events.csv`, taken from Pirelli releases with a URL per race. |
| **Wet races** | Intermediates or wets were used at Monaco 2023, Zandvoort 2023, Canada 2024, Silverstone 2024 and São Paulo 2024. The rainfall indicator also fires in four races with no intermediates. | `wet_conditions` applies from the first wet stint onward. Race-level `dry` is retrospective. Rainfall is a column only. |
| **Race distance** | The completed distance is shorter than scheduled at Monza 2023 (51 of 53 laps) and São Paulo 2024 (69 of 71), both after aborted starts. | `race_eligibility` uses the laps completed by the leader before the flag. `race_laps` in `config/reference/events.csv` is the scheduled distance, a scheduled value, not an outcome. For 2023–2024 its source was not recorded. For 2025 it comes from formula1.com's race pages (`formula1.com/en/racing/2025/<race>`, "Number of Laps"), read after the season; it agrees with every distance Pirelli's pre-race pages state (7 races) and with the 2024 distance at the same circuit. |
| **Track status** | There is no track-status endpoint. `GREEN` flags in races mean only "pit exit open". | A state machine over race-control messages ([`evaluation.md`](evaluation.md#lap-classification)). It was checked on the data:<br>• "VSC ending" is followed by TRACK CLEAR 13–15 s later (13/13), and "SC in this lap" by TRACK CLEAR about 80 s later (24/24).<br>• A VSC turned into an SC 3 times.<br>• Neutralised laps run at a median 1.51× (SC) and 1.20× (VSC) the clean pace of their race. |
| **Lap deletions** | `driver_number` is empty. The driver, the lap number or the lap time appear only in the message text, in four formats. | Parsed into `lap_deletions`. A lap is matched by number, or by its time to the millisecond. 21 messages give neither (2 in races) and are listed in the report. |
| **Context cadence** | Weather is sampled every 60 s. Intervals come every 4 s, with gaps of more than an hour under red flags; 58 clean laps have a "+N LAP" value. | As-of joins strictly before the lap start, with sample ages kept. Missing values never exclude a lap. |

### Erratum: restart laps after a red flag

The restart rule (`first_lap`, [`evaluation.md`](evaluation.md#lap-classification)) took the first lap starting at or after the restart. With lap 1 restamped, that was lap 1, so the real restart lap was missed. It now ignores lap 1. 2023–2024 have 148 restart laps (9 restarts, 7 races), and 35 change reason. **16 clean laps become excluded, all at Japan 2024 lap 3.** The other 19 were already excluded (Japan lap 3, `timing_inconsistent`: 1; Monaco 2024 lap 2, `pit_lap`: 16; São Paulo 2023 lap 3, `pit_lap`: 2). The real restart lap is defined by the rule. Independent confirmation exists only at Japan (lap 3: 153.0 s median, against 99.0 s on lap 4) and Monaco (the cars leave the pit lane). Effects on M4 and M5 results: [`modelling_plan.md`](modelling_plan.md#open-items-after-m5).

Unchanged and conservative: at Melbourne 2023, for drivers 1 and 44, the lap that spans the red period and the restart starts before the restart stamp and is `red_flag`. The rule then marks the following lap. That lap is already `red_flag` or `no_timing` except driver 44's lap 10, one lap excluded beyond the rule's intent.

### Erratum: pit passages without a tyre change

Found by the M6 extreme-error detector (D28 in [`modelling_plan.md`](modelling_plan.md#m6-decisions)), a search over forecast errors: at Qatar 2024 driver 44 had four OpenF1 stints on one HARD set. It was admitted on evidence independent of forecast errors: the tyre ages continue exactly (0, 1, 2, 13 at laps 35, 36, 37, 48), the pit records show the passages, and race control gives the safety car through the pit lane (lap 36) and a drive-through penalty (lap 47).

`stints_clean` had taken every OpenF1 stint as a stint, and `pit_stops.tyre_change` was true whenever OpenF1 opened one. Now, in races, an OpenF1 stint on the previous stint's compound whose `tyre_age_at_start` equals the previous one's plus the difference of their OpenF1 starts continues that set. Its passage is a stop without a tyre change; its laps stay pit laps. The continuation's decision time still bounds the availability of the laps around it and of its passage, so no record becomes known earlier than before. Practice and qualifying are unchanged (3,645 such continuations there are runs from the garage).

| Race passages | Red flag | Safety car through the pit lane | Drive-through | Stop-go | Other |
|---|---|---|---|---|---|
| 2023 | 53 (Brazil 17, Netherlands 15, Mexico 11, Australia 10) | 19 (Austria) | 0 | 0 | 3 (Bahrain, Great Britain, Japan) |
| 2024 | 8 (Japan 7, Brazil 1) | 31 (Qatar) | 1 (Qatar) | 3 (Imola, Qatar, Abu Dhabi) | 5 (Japan, Miami, Las Vegas, Qatar, Abu Dhabi) |

Effects on the canonical tables: race stints 2,631 → 2,508; 120 stops become `tyre_change = false` (at 3 Melbourne 2023 passages the same out-lap also starts a new set); no lap changes its exclusion reason. At Melbourne 2023 the tyre age of 247 laps (6 drivers, 214 clean) moves by one lap: the shift rule had applied OpenF1's start age to the out-lap of a passage on the same set. Effects on M4 and M5 results: [`modelling_plan.md`](modelling_plan.md#open-items-after-m5).

### Known issue: Monaco 2024 lap-1 red flag

Monaco 2024 (session 9523) was red-flagged on lap 1. Neither issue below is corrected.
- **Stops:** tyre changes made under the red flag are not in `pit_stops`. The strategy field check therefore reads 0 stops for this race (README, Strategy (2024)).
- **Tyre age:** OpenF1 restamps lap 1 to the resumption, so sets fitted under the red flag likely carry tyre ages one lap high on laps 2–78. This affects 708 history laps of 10 drivers from lap 6 on; compounds are correct. A constant age shift is mostly absorbed by B2's driver-race level. This is a reading of the timing records, not confirmed against an outside source.

## Tyre-age semantics

`tyre_age = tyre_age_at_start + (lap − lap_start) + 1`. The out-lap of a new set has age 1, and neutralised laps count. A pit passage on the same set does not restart the count: the stint continues through it.

When a set appears to be reused within a weekend, its `tyre_age_at_start` equals the earlier stint's start age plus its lap count in 95–99% of candidate matches. So OpenF1 counts out-laps and in-laps over its own stint ranges. This shows consistency with OpenF1's bookkeeping, not independent verification: set identity is not observed. Its reliability for prediction is an M4 topic.

## Availability at the forecast origin

For every candidate next-stint origin (1,451), the fitted stint's `stints_clean` record has `available_at` exactly equal to t0 (the out-lap start). The previous stint's end is likewise available at t0. Under the strict rule `available_at < t0`, neither is visible at t0, so no record carries information about the fitted set before the car leaves the pit lane.

The information set in [`forecasting.md`](forecasting.md#t1-next-stint-forecast-primary) adds the fitted compound and initial tyre age explicitly. From that record the forecasting harness (`Access.fitted_set`) takes these two fields plus the start lap and the C-code, and nothing else. The start lap is the lap the car begins at t0, so its number is observed then, and the C-code is the compound mapped through the event's nomination, which is known before the race. Fields known only later, such as the stint end, stay masked. In 7 cases (Melbourne and Monaco 2023; 4 since the [tyre-passage erratum](#erratum-pit-passages-without-a-tyre-change)) an empty shifted stint and the next stint start on the same out-lap, so both records are known at that t0; the empty stint is superseded and is not a T1 origin.

### Erratum: superseded empty stints

M3's origin counts (1,451 candidates in dry races; 653 eligible in 2023, 654 in 2024) include six empty shifted stints at Melbourne 2023, three of them eligible, that the next stint supersedes on the same out-lap. They are not T1 origins (M5): dry-race origins are 1,445, and eligible ones 650 and 654 (653 after the [restart-lap erratum](#erratum-restart-laps-after-a-red-flag)). They have no targets, so the coverage shares in the report rise slightly in 2023 (coverage at h = 10: 0.925 → 0.929). The M4 statistic `N3:H9` included them: without them its dry-race shares move by less than 0.5 percentage points (at least 3 drivers and 30 laps: 70.6 % → 70.9 %) and its strategy-eligible figures are unchanged. The values cited in [`modelling_plan.md`](modelling_plan.md) are unchanged at their quoted precision; the notebooks are not rerun.

## Assumptions

- `is_pit_out_lap` identifies the out-lap when it conflicts with OpenF1's stint start.
- Flags are matched to laps by time overlap only, because marshal sectors cannot be mapped to car positions.
- An in-lap's status is known once the following lap starts. A lap is classified only when every record it depends on is available; otherwise it is never available.

## Limitations carried into M4

M4 resolves each of these with evidence, or accepts it explicitly: see [`modelling_plan.md`](modelling_plan.md#m3-limitations).

**Practice and qualifying.** Classification is structural only: there is no outlier rule, and push, cool-down and long-run laps are not distinguished.
- **Restarts within a session:** prefix invariance does not hold within these sessions across restarts (qualifying segments, practice). A later stint changes how earlier boundaries and stint ends are decided. Every defined checkpoint (race start, in-race t0) comes after these sessions end, when the truncated and full data coincide. A checkpoint inside a practice or qualifying session needs this fixed first.
- **Never available:** 2,148 practice laps and 474 qualifying laps can never be released to forecasts, mostly laps after a session's last finish.
- **Stints:** 307 practice stints have no usable compound (UNKNOWN or TEST_UNKNOWN; most are in 2023 Hungary FP1). 54 practice and qualifying boundaries are not confirmed by a pit-out flag, and 18 stints are empty after reconstruction.
- **Lap deletions:** 19 practice and qualifying messages cannot be matched to a lap.
- **Alternative tyre allocation:** qualifying compound use was prescribed per segment at the 2023 Hungarian and Italian Grands Prix; the stint counts are dominated by HARD. Qualifying-gap features must account for this.

**Compound × tyre-age support.** The support in `reports/laps_dev.md` is pooled over 2023–2024 and uses the final classification. The contract requires support computed on each walk-forward training window, which is smaller early in 2024.
- **Supported runs:**

  | Compound | Ages with support |
  |---|---|
  | C1 | 2–37 |
  | C2 | 2–46 |
  | C3 | 2–52 |
  | C4 | 2–43 |
  | C5 | 2–15 |
- **C5 is thin:** 335 clean race laps in 44 stints. C1 appears in 11 races. C0 was not nominated.
- **Long tails:** the oldest ages (up to 79 laps on C3) come from long stints after lap-1 red flags.
- **Labels move:** one C-code carries different relative labels at different events (C3 is hard, medium or soft).
- **Open questions for M4:** the reference age, the age at which contiguity is measured, and whether age 2 (the first lap after the out-lap) is representative.

**Forecast coverage.** 8% of eligible next-stint origins have no clean target at stint laps 1–15: 63 one-lap stints, 31 of two or three laps, and 5 longer stints whose laps were all neutralised or red-flagged. The censoring diagnostic (stints that reached h against those that did not) is part of M5.

**Track status.** Flags are matched to laps by time only: 1,160 clean race laps overlap a single yellow and are recorded, not excluded. Double-yellow laps run at 1.008× the clean median, so whether excluding them is needed is open.
