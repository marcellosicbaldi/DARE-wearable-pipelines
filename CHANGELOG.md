# Changelog

## Unreleased

- Export aware L5/M5 daily start times in Rome clock time before summarizing,
  preserving native instants and window selection across DST. Provide a verified
  saved-minute GP clock refresh that changes only four fields in a new versioned
  extraction, with original manifests and all other measurements preserved.

- Add `gp-assemble-dataset` for verified GP-only T0 assembly from saved wrist,
  gait and clinical outputs. Keep mean/median alternatives, missing domains,
  sleep assumptions, gait support and immutable source provenance explicit;
  publish atomically to a new versioned root without inference.

- Handle missing calibrated wrist axes in five-second sleep angles without
  filling native observations. Audit affected epochs as unknown, preserve exact
  finite-input behavior, and support verified cohort exports combining immutable
  parent stages with targeted sleep/HRV recovery outputs.

- Exclude internal unknown recording intervals from sleep wear coverage, union
  them with nonwear without double-counting, and require saved unknown-time
  evidence for aware recordings. Preserve the 85% wear threshold and bounded
  sleep missing-time policy. Find Empatica sleep/activity exports through their
  sensor directory, hash aggregate outputs, and provide a verified summary-only
  refresh into a new directory without repeating signal processing or inference.

- Assume unknown time within an existing SPT is sleep when its cumulative
  duration is at most one hour, without a percentage cutoff. Record this study
  assumption as `sleep-bounded-unknown-v4`, retain observed-only durations and
  bounds, and export assumed-sleep amounts separately. Keep masking for larger
  gaps and support isolated saved-summary refreshes. Apply the shared rule to
  VH2015 and SleepNet without changing labels, wear, boundaries or acquisition time.

- Split BeliefPPG input at native ACC/PPG re-anchors instead of rejecting an
  otherwise valid recording. Match spectral feature counts by trimming only
  unmatched tails, preserve UTC prediction instants, and record portion support
  and trimming in verified timing audits. Invalidate previous HR caches.

- Apply one tracker-based Empatica analysis window to ACC, PPG and temperature
  before calibration or signal processing: the first UTC acquisition sample
  after Rome midnight on the recording date, followed by 168 elapsed hours.
  Share bounds across sleep, circadian, HR, HRV and optional sleep models;
  retain native gaps, audit bounds and invalidate incompatible cached results.

- Route production gait through the pinned official MobGap pipeline with Ionescu
  detection and trust_gravity in a separate environment. Preserve calibrated
  sensor axes for gait and keep episode correction on the posture/TIB path.
  Retire the local stride-edge exclusion from the production path, retain study
  aggregation/counting/support conventions, export aware UTC native results and
  uncertainty, and freeze worker code/model/dependency identities in new runs.
  Refuse existing standalone outputs and publish only verified complete results.

- Preserve UTC in GGIR window/bout exports across Polars and Parquet boundaries.
  Export TIB observed/unknown coverage for every recording, including empty
  tables, without changing detector or TIB decisions. Add verified metadata-only
  derivatives of frozen runs and bounded wrist/back DST comparison commands.

- Adopt the McRoberts study policy of Italian time at setup, then a fixed
  per-recording offset. Prefer source-bound setup manifests, explicitly audit
  recording-start proxies, preserve strict/quarantine checks and reject invalid
  setup anchors. Keep bounded reads on the original setup offset, protect legacy
  output roots and invalidate caches/frozen runs when setup manifests change.
  Align annotation diaries with UTC signals and retain offsets in saved labels.
  Prepare the integrated pipeline on updated main with separate review commits;
  keep source checkouts and private/executed notebooks intact.

- Add a user-run Empatica follow-up notebook and explicit-selection runner for
  reconstructed inputs: full-recording pilots, shared sleep/circadian/activity,
  heart rate, HRV from new SPTs, subset exports and separate optional model runs.
  Protect existing output roots, validate UTC provenance and verify dependency
  outputs before resuming or aggregating; keep lower-back timing separate.
  Map BeliefPPG prediction midpoints onto native PPG acquisition indices, following
  its sample-index convention, and invalidate older HR completion signatures.

- Establish `utc-acquisition-v1` before analysis across Empatica and McRoberts.
  Reconstruct native Empatica streams from UTC microsecond acquisition anchors,
  audit file offsets and exact/conflicting duplicates, and exclude unresolved
  overlapping support without interpolation. Support explicit McRoberts clock
  conventions while preserving strict/quarantine packet handling. Keep Rome calendar
  semantics, 23/25-hour days, elapsed 168-hour caps, UTC predictions, unknown-time
  audits and timestamp-policy cache isolation. Add read-only audits, selected
  reconstruction commands and DST/gap/restart regressions. Historical inputs and
  results remain immutable; migration uses new roots.

- Add an optional shared SleepNet classifier and user-run GP/Empatica T0
  comparison notebook. Five consecutive minutes of SleepNet sleep establish
  boundaries; raw epoch labels inside them determine metrics. Preserve VH2015
  defaults, isolate outputs, pin external model assets and audit missingness.
  Supply each guider's final VH2015 SPT as SleepNet context without padding;
  retain separate guider predictions and mark outside-window epochs unscored.
  Compute metrics from scored epochs despite gaps, retain coverage flags, and
  support read-only recalculation from saved pilot predictions.
  Add an all-subject T0 batch with diary-first nightly selection and HDCZA
  fallback, matched VH2015 SPT inputs, resumable subjects and automatic plots.
  Recalculate saved SleepNet labels in fixed common VH2015 SPTs, without a
  minimum SleepNet sleep bout; separate total/interior wake and preserve the
  original metrics. Pin the explorer to derived common-SPT tables and boundaries.

- Add EmbracePlus AVRO-to-Parquet conversion with a configurable notebook,
  shared reader and GP imports, per-record validation and conversion reports.
  Move the unchanged signal resampling helper into the common package while
  preserving historical lower-back imports.

- Export HRV participant support from unique accepted-window time, full-SPT
  coverage and saved interpolation fractions; preserve QC below three nights
  without adding HRV exclusions. Add contributing-night support audits.
- Require at least 30 usable minutes and 50% full-period coverage for BeliefPPG
  day/night HR, with both sides required for dipping. Count post-filter unique
  two-second output cells, retain rejection reasons and participant support QC,
  expose configurable provisional study thresholds, and save nightly audits
  from standalone and overall aggregation.

- Promote ACC+SQA HRV to the default configuration, CLI and direct Python API.
  Production aggregation uses untrimmed nightly means and participant medians
  with three valid nights, retains zero values and all subjects, and rejects
  legacy window inputs. Route the separate HRV root through overall exports.
- Retire IQR metric trimming and manual RMSSD/SDNN participant exclusions from
  production. Preserve the historical IQR reference only for retrospective
  comparisons; default the HRV playground to untrimmed curves.

- Add a Qt HRV playground with synchronized native PPG, movement/SQA spans,
  old/new IBIs and saved RMSSD estimates, plus night navigation and optional
  one-minute diagnostic RMSSD. Load recovered diagnostics from saved provenance.
- Add a locked optional notebook/Qt runtime compatible with pinned Matplotlib.
- Add a frozen-inventory cohort HRV runner with per-night checkpoints, bounded
  native-time loading, explicit unresolved-DST exclusions and recording logs.
  Add a separate audited duplicate-time recovery pass and combined final view.
- Compare historical and ACC+SQA estimates at night and participant levels,
  including data loss, three-night masking, common-statistic sensitivities and
  matched-night participant summaries, with checksums and scientific plots.
- Add a bounded subject/night comparison of historical saved IBIs with new HRV
  values on identical five-minute boundaries, with original-window reproduction
  checks, quality-rejection flags, source hashes and plots. Crop archived
  intervals before timezone localization so unrelated DST-fold nights do not
  affect a selected night.
- Split the ACC+SQA profile at native clock re-anchors using the model's strict
  affine-grid tolerance. Preserve native samples/timestamps and the model's
  regularity check; keep legacy continuity defaults unchanged.

- Add the explicit `acc_sqa_5min` Empatica HRV profile: native systolic feet,
  exact five-minute windows on a persistent one-minute night grid, existing ACC
  and interval cleanup, and pinned SQA-PhysMD screening with complete support and
  at most 10% flagged time. Separate silver outputs include accepted/rejected
  windows, beat/IBI lineage, quality scores, coverage and nightly summaries.
- Add the optional locked `hrv-sqa` dependency, example/private configuration
  support, and a notebook with extraction disabled by default. Legacy HRV
  configurations retain their method. Initial validation uses synthetic signals;
  the bounded comparison pilot remains separate from a cohort extraction.

- Add participant-level sleep columns with diary-first, HDCZA-second selection
  after exclusions and the three-night minimum. Retain the guider-specific
  metrics and export the selected source/count. Add SPT duration in minutes,
  calculated nightly from complete timestamps before mean/median aggregation.
- Add metric-specific GP gait quality support: at least 10 usable bouts/day
  for averages and 20 for P90/CV, on wear-valid completed days, with at least
  three supported days per metric. Reproduce physiological exclusions from
  saved bouts and clinical metadata, verify daily estimates, retain support
  counts, and export a day/metric audit. Document these as provisional study
  criteria and retain Ravenna's existing policy.
- Require at least 85% estimated wrist wear in each GP/Empatica sleep guider
  before aggregating nightly metrics and counts. Export both guider and SPT
  coverage, account for unobserved recording edges, union overlapping nonwear,
  and fail explicitly when saved coverage evidence is missing. Retain the
  Ravenna adapter's existing policy.
- Restrict daytime HR to consecutive local noon-to-noon sleep nights and
  strictly positive intervals shorter than 24 hours. Exclude rejected periods
  from daytime medians and dip counts, retain nocturnal HR independently, and
  expose the rejection reason in the nightly audit.

## 0.3.0 — 2026-11-30

- Split HRV processing at isolated off-cadence timestamp boundaries in either
  wrist stream, retaining the original samples and times. Continue rejecting
  a mismatched nominal frequency, duplicate timestamps and reversed time.
  Invalidate older HRV completion signatures when rerunning that pipeline.
- Return an empty quiet-period table when movement covers an entire HRV
  processing segment, instead of failing on an untyped empty time column.
- Honor the configured elapsed protocol limit in serial and parallel nonwear
  assessments. Include it in nonwear provenance and completion signatures;
  retain the historical sample cap when the elapsed limit is omitted.
- Move macOS CI to the supported Apple Silicon `macos-15` runner after the
  retirement of `macos-14`.
- Declare the reviewed GP T0 profile in the standard GP example, with explicit
  timestamp recovery and inversion-only options. Retain compatibility API
  defaults and the Ravenna nonwear example; existing private TOML files require
  explicit activation. Document the fixed benchmark and its false-positive cost.
- Add a configurable joint wear report from saved McRoberts/Empatica intervals,
  with shared 168-hour windows, exact overlap, censoring QC and input hashes.
- Remove study-specific identifiers and recording dates from public research
  examples and reference-correction tooling. Keep corrections in private inputs.
- Correct gait step/turn counts and use participant height for DMO plausibility
  thresholds while retaining sensor height for stride-length calculation.
- Add the pinned Python GGIR 2023 implementation, optional gyro wear override,
  conservative timestamp-anchor quarantine, annotation UI and comparison tools.

- Add a T0-only full GP run profile with the selected nonwear algorithm and
  shared binary belt-inversion correction for gait and lying/TIB. Reverse
  vertical/ML in both triads while preserving PA; disable gait tilt alignment
  by default. Export walking-evidence QC and uncertain orientation coverage.

- Add the selected lower-back nonwear profile: 30-minute ACC windows on a
  one-minute grid, with a 30-second/50%-overlap gyro respiration override and
  final 15-minute minimum bout duration. Preserve compatibility API settings.
- Add an explicit elapsed protocol limit and timestamp-gap segmentation for the
  selected profile, matching the reviewed benchmark's observation window.
- Add a full GP lower-back batch launcher with frozen inventories, separate
  output directories, sequential recording workers, per-recording logs,
  checksum-verified resume and gait/TIB aggregation. Cohort execution remains a
  user action; preparing the code does not run participant recordings.

## 0.2.0 — 2026-10-06

- Rename the studies to DARE-FALLSPREDICT GP and DARE-FALLSPREDICT.
- Rename Python packages: `gp_pipeline` → `fallspredict_gp_pipeline`, and
  `ravenna_pipeline` → `fallspredict_pipeline`. Update Python imports and
  `python -m` invocations when upgrading from 0.1.0.
- Retain existing console command names, configuration filenames, input/output
  paths and cohort codes (`BO`/`RA`) for compatibility with existing analyses.
- Separate study display names from legacy clinical data folder names.

## 0.1.0 — 2026-10-06

First consolidated release for the DARE-FALLSPREDICT GP and DARE-FALLSPREDICT wearable
processing workflows.

- Shared `dare_wearables` core with separate cohort configuration and commands.
- Empatica EmbracePlus and GENEActiv sleep, circadian rhythm and activity processing;
  lower-back gait/posture, HR/HRV and clinical aggregation.
- Corrected timestamp alignment, gap/nonwear handling, zero-gait days and
  participant matching; explicit HRV interpolation reporting and rerun checks.
- Locked Python 3.11 environment, optional BeliefPPG heart-rate installation,
  synthetic regressions and GitHub distribution checks.
- MIT project license with retained third-party notices and method attribution.

Synthetic regression and model-loading checks do not establish clinical accuracy
or equivalence on private study recordings.
