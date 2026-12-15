# Five-minute ACC+SQA HRV

The production default `acc_sqa_5min` implements the paper's primary wearable
method for Empatica EmbracePlus. Configurations without a method, the direct
Python API, and both cohort compatibility imports all use this method.
Historical extraction requires an explicit `method = "legacy"`.
The validated cohort comparison remains available as a separate frozen run.

## Configuration and output destination

Install the optional CPU inference dependency and prepare a configuration:

```bash
uv sync --locked --extra hrv-sqa
cp configs/hrv.example.toml configs/hrv.local.toml
```

Set `input_root` and `sleep_output_root` to the existing silver tree. Set
`output_root` to a **new, nonoverlapping silver tree**. The example uses
`~/dare-data/silver_hrv_acc_sqa`. The runner rejects a shared or nested output
root before creating outputs. It reads the original PPG, ACC and sleep files;
all new results go to the new tree:

```text
silver_hrv_acc_sqa/<participant>/<visit>/Empatica/hrv/
silver_hrv_acc_sqa/<participant>/<visit>/Empatica/nocturnal_bursts/
```

After inspecting paths and participant selection, a future extraction can use:

```bash
gp-hrv --config configs/hrv.local.toml --participant 900001
```

The notebook `notebooks/run_hrv_acc_sqa_pipeline.ipynb` loads the configuration
and leaves processing disabled until `RUN_EXTRACTION` is explicitly set to true.
Creating the configuration or importing the module does not download a model or
process recordings. A new configuration does not itself create physiological
results.

## Frozen processing

1. Select SPT bounds using the existing sleep-guider priority: sleep diary,
   HDCZA, then lower-back TIB. The scope is the selected SPT, including wake
   inside it. These are not PSG-confirmed sleep-only estimates.
2. Split at missing, nonfinite or off-cadence samples in either 64-Hz stream.
   Native timestamps and signal values are retained. Revision 2 uses the SQA
   affine-grid tolerances (`rtol=1e-5`, absolute tolerance 20 ns), splitting at
   small native clock re-anchors that the legacy 2% cadence tolerance permits.
   Shared-reader defaults remain unchanged. The model's regular-grid check is
   retained; source timestamps and IBIs are never regularized to satisfy it.
3. Apply the existing 0.035-g ACC-envelope screen, merge burst gaps shorter than
   five seconds, retain bursts at least two seconds long, and pad their ends by
   one second. Padded intervals are unioned before taking the quiet complement.
4. Detect native systolic feet using MSPTDfast's second return on raw quiet
   PPG supports of at least one minute. Movement-boundary samples are excluded
   from detection. Apply the unchanged local Kubios flags once, mask intervals
   outside 0.3–2.0 seconds, and linearly interpolate only within the same quiet
   support. This changes interval values, without inserting or moving beats.
5. Generate exact five-minute windows on a persistent 60-second grid anchored
   to each selected SPT start. Windows must fit entirely inside one quiet,
   continuous support. There is no short-window fallback or extra end-aligned
   HRV window. This uses the latest paper comparison's common-grid convention;
   older paper analyses used a grid anchored to each quiet segment.
6. Run SQA-PhysMD on each physical support that contains an HRV candidate,
   before cropping its scores to quiet windows. Its separate model path uses a
   causal second-order 0.5–2.5-Hz filter, 10-second inputs resampled to 30 Hz,
   per-input normalization, a five-second hop and seed zero. Overlap predictions
   are averaged on the native grid. Beat detection still uses native raw PPG.
7. Count **all** native time whose averaged artifact score is at least 0.5.
   Accept a five-minute window only with complete score coverage, at most
   30 seconds of flagged time, and at least 30 finite positive cleaned intervals.
   Equality at 30 seconds passes. Unknown scores reject the window. This rule
   does not cap the proportion of interpolated intervals.
8. Calculate the unchanged RMSSD and sample SDNN formulas in milliseconds,
   original PIP as a fraction (including its original tie handling), and
   `mean_hr = mean(60000 / interval_ms)` in bpm. Interval-end membership remains
   inclusive. Successive differences never join different support segments.

The profile enforces these parameters. It uses the released model from
PhysioKit revision `b15f4d79980d3934f1be752897702d3c8399908e`, with checksum-verified
source, configuration and weights. CPU PyTorch inference loads all inference
weights strictly after the reviewed adaptation of its training-only head and
fixed bias. The MIT notice is in `licenses/physiokit-LICENSE.txt`. Assets are
downloaded only on the first eligible extraction and cached under
`<output_root>/.models/sqa_physmd`, or the configured absolute `sqa_cache_dir`.

## Saved results and aggregation

`hrv_night.csv` contains accepted windows. `hrv_windows_all.csv` also contains
quality-rejected and interval-ineligible candidates, with their metrics where
calculable, flags and rejection reasons. `quiet_periods.csv` records short or
undetectable quiet supports. The parquet exports retain native beats,
raw/masked/cleaned IBIs, beat and interval IDs, interpolation reasons and native
sample quality predictions. The burst folder distinguishes detected bursts from
the padded exclusions actually used.

`hrv_nightly_summary.csv` reports both means and medians of accepted window
metrics, candidate/retained counts and the union of retained time. Overlapping
five-minute windows never count the same time twice for coverage.

`hrv_participant_summary.csv` reports the median across nightly means and the
median across nightly medians. Each metric requires at least three valid nights;
counts remain visible if a summary is masked. No nonpositive-value or
median ±3-IQR trimming is applied in these new summaries. Zero RMSSD is retained.
Production aggregation also exports minimum/median unique retained minutes,
SPT coverage fractions and window counts across contributing nights, total
unique retained minutes, the median of nightly window-median interpolation
fractions, and the maximum accepted-window interpolation fraction. QC survives
the participant minimum. Interpolation summaries describe overlapping windows,
not distinct IBIs, and impose no new rejection rule. See the
[field definitions](aggregation_thresholds_and_nonwear.md#hrv-support-calculation-and-exports).
Production `gp-aggregate-hrv` and `gp-aggregate-all` use the same primary
statistic: mean accepted window values within each night, then median nightly
means across at least three valid nights per metric. One accepted window is
enough for a nightly value; no minimum coverage percentage is imposed.
Zero values are retained. Neither IQR trimming nor manual HRV participant
exclusions are applied at any production aggregation stage.

`gp-aggregate-all --hrv-silver-root <new-root>` combines this separate root with
the existing sensor silver tree. Its HRV loader rejects legacy window files.
Subjects with zero accepted windows remain in exports with zero counts and
missing metrics. The historical `hrv_<visit>_median.csv` filename is retained,
with an aggregation JSON recording the source and statistics; the median now
refers to the median of nightly means. Old IQR threshold/discard exports are
retired. Historical IQR calculations live only in `visualization/hrv_legacy.py`
for reproducing old comparisons; the playground defaults to untrimmed curves.
The separate manual sleep/circadian policy remains available. The deprecated
`manual_exclusions.rmssd_sdnn_ids` configuration key is ignored, even when an
archived file still contains IDs. HRV exclusion flags remain zero for schema
compatibility.

Both standalone and overall writers save `hrv_<visit>_support_nightly.csv` for
contributing nights. The aggregation loader reads saved window timestamps,
interpolation fractions and the SPT bounds in `hrv_nightly_summary.csv`; missing
or inconsistent support evidence fails explicitly. Existing ACC+SQA production
outputs can be reaggregated without running raw PPG or the SQA model again.

`hrv_provenance.json` records parameters, source identity, implementation and
model hashes, library versions and exclusion counts. The completion manifest
verifies every owned output. Changed configuration, inputs, code, dependency
versions or missing/modified outputs invalidate reuse. Empty completed results
remain auditable and reusable; exceptions remove partial outputs.

## Interpreting changes in RMSSD and mean HR

### Interactive inspection

Open `notebooks/playground_hrv.ipynb` in a fresh Python kernel. It starts with
`%matplotlib qt` and reads the saved cohort inventory and final night index,
including recovered checkpoint paths. It does not rerun extraction or inference.
Install the optional runtime with `uv sync --locked --extra hrv-sqa --extra hrv-explorer`.
The explorer extra pins a Matplotlib-compatible IPython and a Qt binding; restart
an already-running kernel after installation.

Set `RUN_ROOT` to a completed cohort run or its `final` folder, and edit `SUBJECT`
and `NIGHT`. The notebook also accepts ignored private defaults in
`configs/hrv_explorer.local.json`. Subject identifiers and recording paths are
kept outside the saved notebook. All notebook outputs are cleared before commit.

The three linked panels show native PPG, cleaned IBIs in milliseconds, and saved
RMSSD values. Orange spans are the actual padded new-method burst exclusions;
red spans are all native sample runs with SQA artifact score at least 0.5. Gray
marks unscored PPG. Optional purple spans mark corrected/interpolated new IBIs.
The new IBI trace distinguishes all saved intervals before SQA selection from
coverage by retained five-minute windows, without implying beat-level SQA
acceptance. The retained-window decision remains the original five-minute rule.

The default RMSSD plot uses saved five-minute estimates at their original
centers, with a one-minute hop. Legacy short windows are optional. Legacy IQR
thresholds are calculated across all participant windows before selecting the
night; they can be toggled for the old RMSSD trace. The new trace has no IQR
filter. Rejected new candidates can remain visible for inspection. Manual
participant exclusions are not applied by this quality-control viewer.

An optional diagnostic mode recomputes 60-second RMSSD on a common one-minute
grid from saved cleaned IBIs. It requires a complete quiet support, at least
30 intervals and a single interval segment, without IQR filtering. Its new
retained markers require full coverage by accepted five-minute windows. This
diagnostic does not replace any saved HRV estimate.

Zoom/pan any panel or drag the night-range slider. Shift+Left/Right move one
visible page and Shift+Home returns to the start. Only overview rendering is
thinned, retaining native extrema; zoom restores every raw sample. Lines break
at timestamp gaps and nonfinite source samples. The reusable loader and plotting
functions are in `dare_wearables.visualization.hrv`, separate from extraction.

### Comparing estimates

For identical cleaned intervals, RMSSD and mean HR use the same formulas as
the previous pipeline. Differences in future participant estimates will come
from selecting exact five-minute windows, their fixed grid, PPG quality
rejection, movement-boundary handling, and the chosen summary statistic.
The magnitude and direction cannot be measured without processing the new
profile on the same recordings. No increase or decrease is assumed.

Synthetic validation covers the 30-second acceptance boundary, brief artifact
episodes, unknown scores, gaps, interval adjacency, formula parity, three-night
support, time-union coverage, output isolation, failures and cache invalidation.
The released-model smoke test can be repeated in an environment with the
`hrv-sqa` extra by setting `DARE_SQA_MODEL_CACHE` to the model-cache root and
running `python -m unittest discover -s tests -p 'test_hrv_sqa_inference.py'`.
It uses 30 seconds of generated PPG and checks weight loading, reproducibility,
native sample mapping, flat signals and a missing sample.

For a small real-data comparison, `scripts/compare_hrv_subject_windows.py` accepts
a frozen selection JSON, the new-method configuration, a separate pilot silver
root, a report directory and the existing model-cache root. It is limited to five
subjects and one saved legacy night each. The harness reads only each selected
night from the raw source and uses the historical saved SPT bounds. It verifies
that the historical saved IBIs reproduce every original window before comparing
them with the new pipeline on identical five-minute boundaries. Native grid
differences are explicit; nearby windows are never silently paired. Intervals
cannot cross an uncovered legacy quiet-support gap. CSVs contain both accepted
and rejected candidates, signed changes and support flags; source-reference
hashes, configuration and selection are retained in the pilot manifest.

## Checkpointed cohort extraction and comparison

`scripts/run_hrv_cohort_comparison.py` freezes the available recordings and the
existing sleep-selector bounds before extraction. The inventory includes source
identities, historical HRV checksums and an exact mapping to historical night
numbers. The visit is taken from the configuration. A separate run root is
required, outside the original silver tree:

```bash
python scripts/run_hrv_cohort_comparison.py \
  --config configs/hrv_acc_sqa.local.toml \
  --model-cache /absolute/path/to/sqa_physmd \
  --inventory /absolute/path/to/frozen_inventory.json --inventory-only
python scripts/run_hrv_cohort_comparison.py \
  --config configs/hrv_acc_sqa.local.toml \
  --model-cache /absolute/path/to/sqa_physmd \
  --inventory /absolute/path/to/frozen_inventory.json \
  --run-root /absolute/path/to/silver_hrv_acc_sqa/cohort_run
```

The bounded reader loads native source files once per recording and crops each
selected SPT before localizing times. Aware timestamps retain their physical
instants. Ambiguous or nonexistent naive local times are excluded and counted;
no DST-fold assignment is guessed. Extraction uses at most four recording
workers, further limited by available memory and CPU cores, and one inference
thread per worker. Each night has its own loggable result and hash-verified
checkpoint. Resume requires the same frozen inventory, adapter, code,
configuration, dependency versions and complete output checksums.

Native diagnostic parquets remain under `night_runs/`. Per-participant CSVs
under `silver/` combine all selected nights, retaining failed and zero-yield
nights in the nightly summaries and output index. `progress.json`, individual
progress files and `cohort_status.csv` expose progress without treating an empty
completed night as an extraction failure.

If duplicate source times cause failures, the separate
`scripts/recover_hrv_cohort_nights.py` pass requires the original extraction to
finish and writes a new recovery root and final combined view. It collapses
identical duplicate rows only when every signal column agrees, and excludes
all rows at a timestamp containing conflicting values. Missing samples remain
gaps for the existing continuity checks. Each affected timestamp and stream is
audited. For nights that fail the configured-frequency check, the recovery pass
keeps only maximal runs of consecutive native 64-Hz samples long enough for a
full five-minute window. It quarantines all remaining samples, without choosing
one interleaved grid, resampling or altering time. These source ranges are also
audited. A night with no eligible native support completes with zero windows;
an unresolved SPT boundary remains an explicit failure. Original source files
and completed night outputs are retained; the
final view records explicit checkpoint paths and recovery counts. The same
three-night participant requirement applies after recovery.

`scripts/report_hrv_cohort_differences.py --run-root <completed-run-or-final-view>
--report-dir <new-report-directory>` verifies the historical references and
consolidated checkpoints before comparing nights using their frozen mapping.
It refuses an incomplete run unless `--allow-partial` is explicitly supplied;
such reports identify themselves as partial.

The primary CSVs, `night_differences.csv` and
`participant_differences.csv`, compare the historical filtered nightly medians
with the new untrimmed nightly means. Participant values are the median across
those nightly estimates, requiring three valid nights per metric. Differences
are **new minus previous**; PIP is stored as a fraction with an additional
percentage-point delta. Unavailable pairs remain missing, with support counts
and loss/gain indicators. Sensor comparisons precede clinical/manual cohort
exclusions and do not overwrite existing cohort exports.

Sensitivity CSVs use untrimmed nightly medians in both pipelines or untrimmed
nightly means in both pipelines. Each participant comparison is also repeated
on the intersection of valid nights, requiring at least three common nights.
These distinguish the effect of summary rules and night availability from
changes in window selection. `cohort_difference_summary.csv` gives paired
counts, signed median/IQR differences and absolute-difference quantiles.
Scatter plots, difference distributions, largest-change tables and a report
manifest are saved beside the full CSVs.

ECG correction, ECG artifact exclusions, PSG stage selection and the proposed
manual ECG audit belong to the validation project; they are not prerequisites
for this wearable-only extraction. The paper's accuracy estimates do not
establish the accuracy of every new DARE recording.
