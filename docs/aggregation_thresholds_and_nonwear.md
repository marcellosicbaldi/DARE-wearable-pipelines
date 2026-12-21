# Aggregation Thresholds and Nonwear Handling

This note summarizes the default GP pipeline rules for deciding whether data are usable for gait, sleep, physical activity, cardio, and circadian outputs, and how nonwear or invalid data are handled.

Scope: the `src/fallspredict_gp_pipeline` package and the current config defaults in `configs/`.
The final cohort minimum-data rule was updated on 2026-10-02.

The final `gp-aggregate-cohorts` step requires at least **3 valid days/nights**
for gait, each sleep guider, HR, HRV and activity intensity. It masks the
corresponding measurements below that minimum and preserves QC counts.
HR and HRV aggregation now export independent coverage counts and also apply
the minimum themselves. Circadian processing already requires three valid days
upstream. See [the count definitions and rerun instructions](combined_cohorts.md#minimum-three-valid-days-or-nights).
The table below distinguishes those final masks from the daily/window rules.

## Quick Reference

| Domain | Default minimum data rule | Where the rule is applied | Subject-level aggregation behavior |
| --- | --- | --- | --- |
| Gait | Completed days with `valid_hours > 16.0`, where `valid_hours = hours - nonwear_time_minutes / 60`. GP quality additionally needs 10 usable bouts/day for averages or 20 for P90/CV. | `gp-aggregate-gait` / `aggregate_gait()`; final mask in `gp-aggregate-cohorts` | Amount averages valid days. GP quality averages metric-specific supported days and needs at least 3 of its own days. Historical/Ravenna quality retains its existing policy. |
| Sleep | GP/Empatica requires at least 85% estimated wrist wear within each guider window, a recognized guider and an identified SPT. | `gp-aggregate-sleep` / `aggregate_sleep()`; final mask in `gp-aggregate-cohorts` | Only qualifying nights contribute to mean/median metrics and night counts; final analysis masks a guider below 3 nights. |
| Physical activity / activity intensity | A day is valid when wear time is at least `18.0` hours. At least `3` valid days are required by default, and at most the first `7` valid days are retained. | Activity-intensity pipeline before `activity_intensity_summary.csv` is written | The aggregation module reads the pipeline summary and applies no additional hour threshold. |
| Circadian | Same day rule as activity: at least `18.0` wear hours per day, at least `3` valid days by default, at most the first `7` valid days. | Circadian pipeline before `circadian_metrics.csv` is written | The aggregation module appends the first row of `circadian_metrics.csv`; it applies no additional hour threshold. |
| Cardio - BeliefPPG heart rate | Each day/night period needs at least `30` usable post-filter minutes and `50%` coverage of the full period. Processing retains its continuous-portion requirements. | HR aggregation before valid-period counting; final cohort mask | Day HR and night HR each need 3 supported periods. Dipping needs both sides supported and at least 3 pairs. These are provisional study criteria. |
| Cardio - HRV | Exact `5 min` windows, `1 min` step, at least `30` finite positive cleaned intervals, complete SQA coverage and at most `30 s` flagged time. | HRV processing and aggregation; final cohort mask | Means of accepted windows per night, then median of nightly means. Each metric requires 3 contributing nights; one accepted window suffices per night. Coverage/interpolation QC adds no new exclusions. |

Most thresholds above are defaults in function signatures or CLI arguments, not hard-coded study constants. Gait's `--min-valid-hours` can be changed at aggregation time. Activity and circadian defaults can be changed when calling the wrist pipeline.

## Domain Details

### Gait

The lower-back gait daily files include `hours` and `nonwear_time_minutes`. Subject-level gait aggregation computes:

```text
valid_hours = hours - nonwear_time_minutes / 60
valid_day = valid_hours > min_valid_hours
```

DARE-FALLSPREDICT GP also has legacy daily files (including the July 2026 exports) with
**no nonwear columns**, produced after nonwear samples had already been
removed. For that format, `hours` is the retained wear duration and
`valid_hours = hours`. The DARE-FALLSPREDICT GP loader distinguishes these formats per file
before concatenation. An absent nonwear column is not the same as missing
values inside an existing nonwear column: the latter cause an explicit error,
as do missing/nonnumeric hours. DARE-FALLSPREDICT requires explicit nonwear minutes.
The daily diagnostic `valid_hours_source` records the interpretation and is
not exported as a participant feature. No zero nonwear values are imputed.

This fixes the October refresh's false all-zero DARE-FALLSPREDICT GP counts: concatenation
previously introduced NaN nonwear values for legacy files, and `NaN > 16`
silently evaluated to False. Private diagnostic scripts and results are not distributed.

The default `min_valid_hours` is `16.0`, and the comparison is strictly greater than 16 hours.

New daily exports also require `processing_status = completed` for a valid
amount day. Gait runs only on continuous wear segments of at least 100 samples
at the lower-back protocol's 100 Hz. Nonwear and timestamp gaps end a segment.
All segment bouts are combined before daily MobGap aggregation. A processed
day without bouts has zero amount features and undefined gait quality; a day
without eligible wear has undefined amounts and
`processing_status = insufficient_continuous_wear`. The daily table reports
`unprocessed_wear_seconds` for wear fragments shorter than the segment minimum.
That field is diagnostic and is excluded from participant feature averages.

The production lower-back runner applies only binary belt inversion, using
walking during continuous wear as evidence. A confirmed inversion reverses
vertical and ML for both ACC and gyro and preserves PA; no tilt alignment is
applied. Gait and lying consume the same corrected signals. The belt must
preserve the face toward the body. Walking detection uses acceleration norm,
which is invariant to this rotation. Uncertain/conflicting episodes retain
their input axes and explicit recording-level orientation QC. TIB exports
include uncertain orientation coverage and a review flag without altering the
existing TIB-valid criteria. Experimental per-sequence tilt alignment requires
an explicit API option and is disabled in production.

`step_count` and `n_raw_initial_contacts` count distinct detected contacts between
the endpoint contacts of each assembled walking bout, including both endpoints;
they are no longer counts of retained stride rows. `n_strides` retains that
separate quantity. `n_turns` counts turns whose midpoint belongs to the bout's
half-open interval. Count fields are populated from events, not averaged from
missing stride columns. DMO plausibility thresholds use total participant
height; sensor height is used only for stride length. Direct integrations can
pass `participant_height_m`; omitting it disables the additional height-based
threshold rather than substituting sensor height.

Aggregation then separates features into two groups:

- Amount features: `total_walking_duration_min`, `step_count`, and `wb_*__count` / `wb_*__sum` features. These are averaged only over valid days.
- GP gait quality: use only wear-valid, completed days with enough usable bouts
  for that particular metric, as described below. The shared historical mode
  (`quality_rule=None`) and Ravenna adapter retain their existing aggregation.

The gait export includes `gait_n_days`, `gait_n_valid_days`, and `gait_mean_valid_hours`.

#### GP gait quality support

The GP adapter now requires the saved `<subject>_per_wb.csv` and the original
clinical metadata (`--redcap-csv`) used for physiological exclusions. It
reconstructs the pinned mobgap 1.0.0 masks using baseline diagnosis and total
body height, including dependent speed exclusions when cadence or stride
length is implausible. Reconstructed daily values must match the saved daily
estimates; a mismatch or missing support evidence raises an error.

| Daily summary | Minimum usable bouts on that day | Minimum supported days |
| --- | ---: | ---: |
| Mean speed, cadence, stride length or stride duration | 10 | 3 |
| Median bout duration (`wb_all__duration_s__avg`) | 10 | 3 |
| 90th percentiles | 20 | 3 |
| Between-bout coefficient of variation (`__var`) | 20 | 3 |

These bout thresholds are provisional study support rules, **not validated
Mobilise-D defaults**. The 20-bout threshold provides a stricter floor for
distribution summaries; it does not establish their reliability. Use the
extraction's threshold, resampling and five-day sensitivity tables to assess
precision and selection effects. Published Mobilise-D evidence supports three
days as a general compromise and finds greater day requirements for some
variability measures ([Buekers et al., 2025](https://doi.org/10.1186/s12966-025-01851-3)).
Its wear-time recommendation concerns waking hours; it is not equivalent to
this extraction's existing `>16 h` calendar-day wear criterion.

Support is metric-specific, after exclusions, and uses the metric's duration
category: all bouts, `10 < duration <= 30 s`, `>10 s`, or `>30 s`. Neither total
daily steps nor a duration-category bout count substitutes for usable speed
bouts. Stride counts describe assembled strides **inside contributing bouts**;
they do not assert that every individual stride has a valid metric estimate.
Many strides within one bout cannot substitute for multiple bouts.

Participant values are equal-weight means of supported **daily summaries**.
An average of daily P90s is not a pooled-bout P90; an average of daily CVs is
not a pooled CV. In mobgap, `__var` is sample SD/mean between bout-level values,
stored as a ratio, not a percentage or stride-to-stride variability. The
`wb_all__duration_s__avg` daily statistic is a median despite its name.
See the [versioned mobgap definitions](https://mobgap.readthedocs.io/en/v1.0.0/modules/generated/aggregation/mobgap.aggregation.MobilisedAggregator.html).

Each supported quality feature exports `__n_valid_days`, `__n_bouts` and
`__n_strides` alongside its value. Counts include only qualifying days and
remain visible when the value is masked for fewer than three days. The
`gait_quality_support_rule = bout_support_v1` marker identifies this policy.
`gp-aggregate-gait` also writes `gait_T0_quality_qc.csv`, one row per
participant/day/metric, with counts, thresholds, eligibility and rejection
reason. Missing estimates are NaN; valid zero-walking days still contribute
zero to walking amount and provide no gait-quality support.

CLI overrides are `--min-quality-bouts-mean`, `--min-quality-bouts-p90`,
`--min-quality-bouts-cv` and `--min-quality-days` (at least three). The GP overall
aggregator passes its REDCap input through to this assessment. Ravenna's
participant-level exports do not contain the per-bout evidence required to
retrofit this policy and retain their existing rules.

The final `gp-aggregate-cohorts` analysis step additionally masks all gait
measurements for DARE-FALLSPREDICT GP and DARE-FALLSPREDICT rows where `gait_n_valid_days < 3`, while
preserving QC fields. Refreshed GP quality also requires its own metric-specific
supported-day count; other cohorts retain their existing policy. Missing
valid-day counts are not treated as zero; populated measurements without counts
require a refreshed source aggregation. The clinic-measured `gait_speed` in the
clinical data is preserved. See [combined cohort exclusions](combined_cohorts.md#minimum-three-valid-days-or-nights).

### Sleep

The GP/Empatica sleep aggregation reads `sleep_output_all_guiders.csv`, keeps a
recognized guider source and, if present, `spt_found = true`, then requires
**at least 85% estimated wrist wear within that guider window**. It calculates
coverage from `sleep_nonwear_windows.csv`, `sleep_unknown_time.csv` and the
observation span in `recording_info.csv`. Internal acquisition gaps, quarantined
observations and time outside the recorded span supply no wear evidence.
Intervals are clipped and unioned before subtraction. An interval marked both
unknown and nonwear counts only as unknown; the audit partitions the elapsed
window into observed wear, observed nonwear and unobserved support.
Aware recordings require an explicit unknown-time table, which may be empty;
missing evidence raises an error. Historical naive files without that audit
retain the earlier span-only behavior, labelled `sleep-wear-legacy-span-v1`.

This study rule is applied independently to diary, HDCZA and lower-back guiders,
before averaging or counting nights. Guider coverage is the default because an
SPT based on retained SIBs can shrink to a short fragment after much of the
intended night was not recorded. Both guider and SPT coverage are reported in
`sleep_T0_wear_qc.csv` by `gp-aggregate-sleep`; the returned subject-level schema
is preserved. `--wear-window spt` selects the alternative denominator and
`--min-wear-fraction` controls the threshold. Exactly 85% passes. These are
algorithm-defined wear estimates, not confirmed physical wear.

`sleep-wear-observed-support-v2` records the corrected calculation. The QC table
includes internal unknown minutes, recording-edge unknown minutes, observed
minutes and wear minutes for each denominator. UTC interval arithmetic preserves
both autumn occurrences and elapsed 23/25-hour local dates. The separate sleep
summary policy assumes missing time is sleep when cumulative unknown time in
the existing SPT is at most one hour, with no percentage cutoff. Assumed and
observed durations are audited separately; unknown time still supplies no wear
evidence. Changing wear coverage does not change this limit, labels or detector
boundaries. Export metadata records the active coverage and summary policies.

The shared API accepts `min_wear_fraction=None` for an explicit historical run.
The Ravenna adapter retains its existing policy; this change concerns the
reviewed GP/Empatica extraction. Final cohort assembly still requires at least
3 qualifying nights per guider. Rebuild the GP sensor aggregate before final
cohort assembly: an old participant-level CSV cannot reconstruct nightly wear.

Sleep is summarized separately for each guider:

- `sleep_diary`
- `HDCZA`
- `lower_back_tib`

For each guider, the export reports `*_n_valid_nights` and mean/median sleep metrics. Final cohort assembly masks that guider's measurements below 3 nights while retaining the count and participant row.

Important upstream sleep thresholds:

- SIB sleep bouts use a minimum sustained-inactivity bout duration of `5 min`.
- HDCZA SPT detection uses 5-second angle epochs.
- HDCZA removes no-movement blocks of `<= 30 min`, bridges gaps `< 60 min`, and keeps the longest resulting block.
- The default HDCZA threshold is `10th percentile * 15` of the 5-minute rolling median absolute z-angle change, clamped to `0.13-0.50`.

If `lower_back_tib` guider windows are generated by this repo's lower-back TIB pipeline, that upstream TIB QC has additional night-wear requirements: at least `8 h` wear in the 18:00-11:00 night window, maximum continuous night nonwear `< 3 h`, at least `85%` wear inside the TIB window, TIB duration between `3 h` and `14 h`, and at least `4 h` overlap with the night window.

### Physical Activity / Activity Intensity

The activity-intensity stage builds 5-second ENMO epochs, marks missing and nonwear epochs as invalid, and summarizes each analysis day. A day is valid when:

```text
valid_hours >= 18.0
```

By default, the stage requires at least `3` valid days. If more are available, only the first `7` valid days are retained. If the retained epochs do not overlap any selected sleep-period-time window, the activity stage is skipped.

In the combined wrist runner, activity-intensity SPT windows are selected from sleep output with priority `sleep_diary`, then `HDCZA`. Lower-back TIB is summarized in sleep outputs but is not used for activity-intensity SPT segmentation.

The aggregation module reads `activity_intensity_summary.csv` and carries forward the pipeline summary fields, including:

- `activity_n_valid_days`
- `activity_day_window_min_mean`
- observed and imputed minutes
- inactive, light, moderate, vigorous, and MVPA minutes

No additional minimum-hour rule is applied at aggregation time.

### Circadian

The circadian stage builds a 1-minute ENMO table and applies the same default day-level validity as activity:

```text
valid_hours >= 18.0
min_valid_days = 3
max_days = 7
```

By default, full 24-hour days are not required. If `max_nonwear_hours` is supplied, the effective wear threshold becomes:

```text
min_wear_hours = 24 - max_nonwear_hours
```

The circadian aggregation step itself does not re-filter by hours. It appends the first row of `circadian_metrics.csv` into the sleep/circadian aggregate output.

### Cardio

There are two cardio-related paths.

BeliefPPG heart rate:

- Splits at gaps in either ACC or PPG. Each stream uses the smaller of the configured `1 s` gap limit and `1.5 / frequency` seconds.
- Trims portions to common temporal coverage and keeps portions, including the first and last, only if they are at least `10 min`.
- Runs BeliefPPG inference only on ACC/PPG portions at least `5 min` long.
- Aggregation trims HR data to the tracker visit window when available, uses selected sleep windows, filters nonpositive and within-period outlier HR values, then computes median day/night HR and HR dip.
- Daytime HR uses only gaps between consecutive local noon-to-noon night dates,
  with `0 < gap < 24 h`. Missing nights are never bridged, even when the selected
  night IDs are consecutive. Rejected candidate periods retain their bounds and
  `day_period_status` in the returned nightly audit, but contribute neither
  daytime HR nor a dip pair. Nocturnal estimates remain independent.
- Each geometrically eligible day/night must also have **at least 30 usable
  minutes AND at least 0.5 coverage**. Equality passes. Both sides must pass for
  a dip pair. Counts are calculated after this check, then the three-period
  participant minimum is applied separately to day HR, night HR and dipping.
  The 30-minute/50% choices are provisional study criteria, not validated
  BeliefPPG thresholds. The existing within-period HR median +/- 3-IQR filter
  remains specific to BeliefPPG HR; HRV does not use it.

#### HR support calculation and exports

Only finite positive HR estimates remaining after the within-period filter
contribute usable time. Repeated timestamps are collapsed to their median
before filtering and estimating HR. A BeliefPPG output represents a two-second
interval centered on its timestamp after the existing time shift. Coverage is
the union of these cells, clipped to the full day/night bounds; gaps are never
filled and sparse timestamps never imply a slower output cadence. Segmentation
uses half-open periods `[start, end)`. This is usable HR coverage, not an
estimate of wrist wear or raw PPG coverage. Visit trimming remains in force.

Participant QC includes `hr_day_usable_minutes_min`,
`hr_day_usable_minutes_median`, `hr_day_coverage_fraction_min`,
`hr_day_coverage_fraction_median`, and their `hr_night_*` counterparts. These
summarize the periods contributing to that HR metric before the participant
three-period mask. `hr_n_rejected_days` and `hr_n_rejected_nights` count
geometrically eligible periods rejected for missing HR or insufficient support;
they do not count missing preceding days or nonconsecutive-night intervals.

`hr_support_rule=hr_period_coverage_v1`, `hr_support_min_usable_minutes`,
`hr_support_min_coverage_fraction` and `hr_support_sample_seconds` record the
policy. All QC survives the three-period mask. No contributing periods means
missing minimum/median QC, rather than a fictitious zero-coverage contribution.

Standalone HR and overall exports save `beliefppg_hr_<visit>_support_nightly.csv`.
It includes usable minutes, full period minutes, coverage fraction, usable
estimate counts and `hr_day_support_status` / `hr_night_support_status`.
Rejection reasons include `no_usable_hr`, `insufficient_minutes`, and
`insufficient_coverage`; multiple reasons are separated by semicolons. Bounds
and coverage remain visible even when the estimate is withheld. The standalone
writer also saves `beliefppg_hr_<visit>_aggregation.json`.

The standalone options are `--min-usable-minutes`, `--min-coverage-fraction`
and `--sample-interval-seconds` (default 2; change only for known different HR
output intervals). Overall exports accept `--hr-min-usable-minutes` and
`--hr-min-coverage-fraction`. Thresholds default to 30 and 0.5 in both paths.

HRV:

The default [`acc_sqa_5min` method](hrv_acc_sqa.md) uses:

- Selected SPT windows, with guider priority `sleep_diary`, `HDCZA`, then `lower_back_tib`.
- Native continuous ACC/PPG supports, the existing acceleration screen and within-support interval cleanup.
- Exact five-minute windows stepped every minute; at least 30 finite positive cleaned intervals.
- Complete SQA coverage and at most 30 seconds of flagged artifacts per five-minute window.
- A nightly mean of accepted window values; one accepted window is sufficient.
- A participant median of nightly means, requiring three valid nights per metric.
- No IQR trimming, nonpositive-value trimming, or manual RMSSD/SDNN participant exclusions. Zero RMSSD/PIP remain valid.

The HRV silver root is separate. Supply `--hrv-silver-root` to overall aggregation
when other sensors live in the original root. Production aggregation rejects
legacy HRV files rather than silently mixing methods. Historical extraction
remains available only with explicit `method = "legacy"`.

#### HRV support calculation and exports

Coverage uses the union of accepted five-minute windows divided by the full
selected SPT duration, including wake inside it. Overlapping windows count time
once; gaps stay uncovered. Datetimes are compared as physical UTC instants,
including across daylight-saving changes. Aggregation requires the accepted
window bounds/interpolation fractions and `hrv_nightly_summary.csv` with
unique nightly SPT bounds. Missing or inconsistent evidence raises an error.
Existing production ACC+SQA outputs contain this evidence; no signal rerun is
needed. Accepted rows with nonfinite physiological metrics are rejected as
inconsistent exports.

The participant fields are:

| QC field | Definition |
| --- | --- |
| `hrv_retained_minutes_total` | Sum of each contributing night's unique retained minutes. Zero when no windows are accepted. |
| `hrv_retained_minutes_per_night_min`, `hrv_retained_minutes_per_night_median` | Minimum and median unique minutes across contributing nights. |
| `hrv_coverage_fraction_per_night_min`, `hrv_coverage_fraction_per_night_median` | Minimum and median retained-time/SPT fraction across contributing nights. |
| `hrv_n_windows_per_night_min`, `hrv_n_windows_per_night_median` | Minimum and median accepted-window counts across contributing nights. These counts are not independent observation counts. |
| `hrv_interpolated_fraction_nightly_median` | Median across nights of each night's median accepted-window interpolated-interval fraction. Each night has equal weight. |
| `hrv_interpolated_fraction_window_max` | Largest interpolated-interval fraction in any accepted window. |

Interpolation QC summarizes the saved `interpolated_fraction` of cleaned
intervals; overlapping windows may contain the same intervals. These fractions
are explicitly window-based, not a deduplicated cohort count of interpolated
IBIs or a fraction of elapsed time. There is no additional interpolation cap,
coverage cutoff or minimum window count for HRV. The physiology estimates and
their existing three-night rule are unchanged.

QC remains available below three contributing nights. With no contributing
nights, minimum/median/maximum QC is missing. Standalone HRV and overall exports
save `hrv_<visit>_support_nightly.csv` for contributing nights. All selected
nights, including zero-window and failed nights, remain in the upstream
`hrv_nightly_summary.csv` audit.

Neither cardio path uses the wrist nonwear table directly, and neither imputes nonwear periods as wearable time.

## Nonwear Detection

### Wrist Empatica EmbracePlus Nonwear

The default GP wrist nonwear method is `empatica_detach`.

It combines two sources:

1. Charging gaps: accelerometer timestamp gaps `> 60 s` are treated as nonwear.
2. DETACH nonwear: DETACH is run on non-charging chunks.

Chunk handling:

- The first non-charging chunk is kept.
- Intermediate non-charging chunks shorter than `10 min` are skipped.
- The last non-charging chunk is kept only if it is at least `10 min`.
- DETACH is only run on chunks with at least `5 min` of accelerometer samples and nonempty temperature data.
- Final charging and DETACH intervals are merged; intervals separated by `<= 10 min` are merged into one nonwear window.

DETACH defaults:

- 1-minute acceleration standard deviation windows.
- Candidate nonwear requires at least `2` axes below `8 mg`.
- At least `90%` of the next `5 min` must satisfy the axis criterion.
- Low temperature cutoff: `26 C`.
- High temperature cutoff: `30 C`.
- Temperature decrease rate for start: `< -0.2 C/min`.
- Temperature increase rate for end: `> 0.1 C/min`.

### Lower-Back Nonwear

Lower-back preprocessing uses the Python port of the GGIR 2023 matched-threshold
detector, with the protocol adaptations below. The historical 2013 implementation
is available explicitly through `method = "current"`.

Compatibility API defaults (the Ravenna example retains this nonwear profile):

- 15-minute medium epochs.
- 60-minute forward windows starting at each 15-minute epoch.
- An axis counts as nonwear when both acceleration range `< 50 mg` and standard deviation `< 13 mg`.
- At least `2` axes are required.
- Generic GGIR wear-gap filling and start-edge correction are applied.
- Recording-end extension and the special final-24-hour download rule are disabled;
  the seven-day protocol/cap does not establish sensor removal.
- With respiration enabled, positive gyro windows (60 s, 50% overlap, strict
  10–30 brpm, any positive axis, all hours) reassign overlapping nonwear to wear.
- The respiration production configuration then reassigns residual bouts shorter
  than 15 minutes as wear; exactly 15 minutes is retained. Gaps remain time-invalid.

The reviewed **GP T0 production profile** in `configs/lower_back.example.toml`
and `configs/lower_back_t0_inversion.example.toml` changes the forward window to
30 minutes, decision step to one minute and gyro window to 30 seconds with
15-second steps. It retains SD/range thresholds, at least two axes, GGIR's
continuity rules and the final 15-minute minimum. GGIR gap-duration thresholds
remain physical hours when changing the decision grid. Its `protocol_hours = 168`
uses elapsed recording time and analysis restarts at every raw timestamp gap,
including gaps in recordings that did not require anchor recovery. Existing
private configurations remain unchanged until the profile is enabled explicitly.
The multi-visit `configs/lower_back_selected_full.example.toml` also declares
these processing parameters, but the completed cohort validation covers T0.
See [the benchmark and promotion notes](lower_back_validation.md) for limitations.

The resulting nonwear bouts are converted into a boolean `wear` mask. Gait processing uses that mask to exclude nonwear and separate wear segments. Aggregation uses `nonwear_time_minutes` and `valid_hours`; it does not fill lower-back nonwear values.

Lower-back time-in-bed has one separate correction used only for TIB posture/QC: nonwear bouts up to `2 h` can be flipped back to wear when lying is present immediately before and after the gap within a `2 min` tolerance. This is a TIB-specific wear-mask correction, not gait imputation.

## How Nonwear Is Imputed

The pipeline does not impute raw accelerometer, temperature, or PPG files. Imputation happens only in derived analysis tables after invalid data have been flagged.

Wrist circadian:

- Invalid 1-minute ENMO values are missing minutes or minutes overlapping nonwear.
- After selecting valid days, invalid minutes are replaced by the mean ENMO at the same minute-of-day across the retained valid days.
- If no valid mean exists for that minute-of-day, the fallback value is `0.0`.
- The imputed flag is retained and daily imputed minutes are exported.

Wrist activity intensity:

- Invalid 5-second ENMO epochs are missing epochs or epochs overlapping nonwear.
- After selecting valid days, invalid epochs are replaced by the mean ENMO at the same epoch-of-day across retained valid days.
- If no valid mean exists for that epoch-of-day, the fallback value is `0.0`.
- Observed and imputed minutes are reported separately in the daily and summary outputs.

Sleep HDCZA:

- Missing or nonwear 5-second z-angle epochs are invalid.
- Invalid angle epochs are imputed from the same epoch-of-day across days.
- If some epoch-of-day means are missing, the mean profile is linearly interpolated across clock time.
- With the default `haspt_ignore_invalid = False`, HDCZA uses the imputed angle values during invalid epochs.

Sleep SIB:

- Nonwear angle epochs are set to null.
- There is no SIB imputation; nulls break sustained-inactivity bouts.
- Sleep summaries also report nonwear duration inside each guider window as `nonwear_dur_in_guider`.

Gait and lower-back:

- Gait nonwear is not imputed.
- Nonwear contributes to `nonwear_time_minutes`, which reduces valid hours for gait amount-feature aggregation.
- The TIB-specific short-nonwear correction described above can relabel short nonwear gaps as wear for posture/TIB processing only.

Cardio:

- Heart-rate and HRV pipelines do not use the wrist nonwear windows directly.
- BeliefPPG skips portions that are too short after gaps.
- HRV removes acceleration-burst periods and uses quiet periods.
- HRV artifact handling interpolates cleaned IBI values after beat/artifact filtering; this is beat-signal cleanup, not nonwear imputation.

## Main Source Files

- `src/fallspredict_gp_pipeline/aggregation/gait.py`
- `src/fallspredict_gp_pipeline/aggregation/sleep.py`
- `src/fallspredict_gp_pipeline/aggregation/activity_intensity.py`
- `src/fallspredict_gp_pipeline/aggregation/heart_rate.py`
- `src/fallspredict_gp_pipeline/aggregation/hrv.py`
- `src/fallspredict_gp_pipeline/wrist/circadian/circadian_pipeline_gp.py`
- `src/fallspredict_gp_pipeline/wrist/circadian/circadian_pipeline.py`
- `src/fallspredict_gp_pipeline/wrist/circadian/activity_intensity.py`
- `src/fallspredict_gp_pipeline/wrist/sleep/sleep_pipeline_gp.py`
- `src/fallspredict_gp_pipeline/wrist/sleep/vh2015_sib.py`
- `src/fallspredict_gp_pipeline/wrist/sleep/vh2018_spt.py`
- `src/fallspredict_gp_pipeline/wrist/nonwear/nimbaldetach.py`
- `src/fallspredict_gp_pipeline/lower_back/preprocessing.py`
- `src/fallspredict_gp_pipeline/lower_back/nonwear/vanhees2013.py`
- `src/fallspredict_gp_pipeline/lower_back/pipeline.py`
- `src/fallspredict_gp_pipeline/wrist/heart_rate/pipeline.py`
- `src/fallspredict_gp_pipeline/wrist/heart_rate_variability/pipeline.py`
