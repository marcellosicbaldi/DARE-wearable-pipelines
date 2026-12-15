# SleepNet sleep/wake comparison

Open `notebooks/compare_sleepnet_vh2015.ipynb` with the repository Python 3.11
kernel. The portable template is a saved-results explorer: select private
`RUN_DIR` and `METRICS_DIR` paths for a UTC-normalized run and its separately saved
common-SPT recalculation. It does not pin a workstation or cohort run.
Run imports and the loader, then the
cohort overview, per-subject nightly table or final Qt plot. `TABLE_SUBJECT`
selects the table participant; `SUBJECT` selects the plot participant.
`SPT_SOURCE="auto"` displays the diary/HDCZA choices already recorded in this
run. The whole-recording plot retains ACC norm, diary spans, two prediction
bars and one shared set of dashed VH2015 SPT lines.

The explorer loads derived CSVs from `METRICS_DIR`, validates their provenance,
and reads the frozen source configuration in `manifest.json`.
It does not create/resume runs, load the model, recalculate metrics or rewrite
saved outputs. Plotting ACC additionally reads the original parquet path in
that subject's `recording_info.csv`. The prior runner notebook is preserved
locally alongside its original run directories. Executed explorers remain local;
the committed template has no outputs, participant identifiers or private paths.

The completed cohort used `guider_policy="diary_then_hdcza"`: selection happened
night by night, before either classifier ran. Valid diary start/end times took
priority for their local noon-to-noon date. HDCZA supplied missing diary nights,
including subjects with no diary at all. Overlapping HDCZA/diary intervals were
also excluded to avoid counting the same period twice. Lower-back TIB was omitted.

Both algorithms used the same selected guider. VH2015 refined it into an SPT
using its sustained inactivity bouts and the existing overlap rules. SleepNet
received that **final VH2015 SPT, with no padding**, rather than the raw diary
or HDCZA window. `guider_source` identifies its origin in the saved tables.
Diary availability did not depend on either classifier's predictions or wear QC.
A diary night with no VH2015 SPT remained unavailable, rather than switching
sources after classification.

## Common-SPT metric recalculation

The current analysis fixes the metric SPT to those same VH2015 start/end times
for both classifiers. **No five-minute SleepNet sleep requirement is applied**.
Every scored SleepNet sleep epoch in the common window contributes to TST;
efficiency is TST / elapsed common SPT. A fully scored all-wake night has valid
zero TST/efficiency. With no scored epochs, primary metrics remain unavailable.
VH2015's saved baseline metrics are unchanged.

`wake_in_spt` sums all scored wake, including leading and trailing wake.
`WASO` separately sums scored wake between first and last observed SleepNet
sleep; it is undefined for an all-wake night. `pre_sleep_wake` and
`post_sleep_wake` expose edge wake. Interior awakenings require observed,
contiguous sleep-to-wake transitions before the last sleep offset. Unknown
time and gaps break runs and transitions; they contribute neither sleep nor
wake. Incomplete 30-second epochs at the fixed input edges remain unscored.
Coverage and unknown duration remain explicit, with the original wear checks.

The recalculation API is
`dare_wearables.wrist.sleep.common_spt.recalculate_common_spt(RUN_DIR)`.
It verifies saved subject hashes and checks that inference bounds match the
final VH2015 SPTs, then calculates metrics from saved labels. It writes a new
`common_spt_metrics_<timestamp>_<suffix>` directory containing the four report
CSVs and `provenance.json`. Original predictions, manifests and metric tables
are preserved. No model runtime or acceleration waveforms are used.

The older SleepNet-derived-boundary analysis described below remains in the
original run tables and the inference pipeline's default behavior. The notebook
uses the common-SPT recalculation. Boundary, SPT-duration and guider-to-SPT
timing deltas are zero by construction and omitted from its comparison views.

The runner API remains in `dare_wearables.wrist.sleep.comparison`. Configuration
comes from `configs/sleepnet_comparison.local.toml` when creating new runs;
`ComparisonConfig` retains `guider_policy="all"` as the default for separate
diary, HDCZA and lower-back scenarios. Saved runs can be resumed only with
matching code, configuration, inventory and input identities.

## Shared classifier interface

The shared sleep functions and both Empatica/GENEActiv cohort adapters accept:

```python
sleep_wake_algorithm="sleepnet"  # "vh2015" remains the default
sleepnet_options=SleepNetOptions(
    inference_python=absolute_python_path,
    source_repo=absolute_asleep_repo_path,
    weights_path=absolute_checkpoint_path,
    boundary_min_minutes=5.0,
)
```

Existing cohort TOML files can set `sleep_wake_algorithm = "sleepnet"` in their
sleep section and add a nested `[empatica_sleep.sleepnet]` or
`[ravenna_sleep.sleepnet]` table with the same options. Config-based SleepNet
runs write `sleep_circadian_sleepnet`; VH2015 retains `sleep_circadian`.
An explicitly supplied low-level `save_folder` is used as supplied. Ravenna has
the interface but has not been piloted. This change does not switch production
defaults or rebuild other production domains.

## Original algorithm-derived five-minute boundary rule

1. Retain all original 30-second SleepNet labels: wake=0, sleep=1–4.
2. Derive consecutive sleep bouts, with the exclusive end of the last epoch.
   Ten sleep epochs are exactly five minutes. Wake, unknown time and nonwear
   break bouts; there is no smoothing or bridging.
3. Use only bouts at least five minutes long to establish boundaries. Preserve
   the existing assignment rule: diary and HDCZA accept overlapping bouts
   without clipping them; lower-back TIB accepts fully contained bouts. Start
   is the first assigned qualifying bout's start; end is the last one's end.
4. Compute metrics from **all raw labels inside that derived SPT**, including
   brief sleep runs. Brief sleep outside those boundaries is outside SPT.
   No qualifying bout means `spt_found=False`, with no fallback boundary.

TST sums sleep inside SPT; WASO sums wake between its sleep bouts; efficiency
is TST/SPT, as in the existing pipeline. Awakening and fragmentation metrics
use raw sleep/wake transitions, so they may differ substantially from VH2015's
five-second angle epochs and sustained inactivity bouts. No additional minimum
wake duration is imposed. `sleep_sib_bouts.csv` and `sleep_sib_in_guider*.csv`
contain the sustained **boundary candidates** in SleepNet mode. Raw sleep bouts
and raw epochs are saved separately; they are the source for interior metrics.

## Input, context and runtime

The inference runner preprocesses/calibrates each participant once, then runs both
classifiers with identical acceleration, nonwear intervals, HDCZA settings and
diary/lower-back files. HDCZA remains van Hees 2018 and is independent of the
sleep/wake algorithm. The fresh VH2015 path preserves its existing scoring.
The fallback policy filters its guider rows before scoring; it does not change
the SPT refinement rules. `saved_baseline_check.csv` optionally compares tables with
previously saved results, without modifying them. A difference may reflect an
older code version, changed input files, cropping or guider selection. In
fallback mode the row set intentionally differs from an all-guider baseline.

SleepNet uses the same pinned pretrained model as the DREAMT/Wearanize+ work:
[asleep 0.4.18, commit 5fad27fc1d9f62e7936b69b6fc94ede8c58fdfd0](https://github.com/OxWearables/asleep/tree/5fad27fc1d9f62e7936b69b6fc94ede8c58fdfd0)
and `sleepnet_apr_16_2024.mdl`. The worker verifies the local source tree and
checkpoint against frozen SHA-256 values before loading. Model code and
weights remain external; there are no automatic downloads, installations or
training. Keep the existing working SleepNet environment, including its
Torch/Hydra dependencies; do not install this project's pinned dependencies
into that environment. The runner preflight checks hashes and package metadata
without constructing the model or reading participant waveforms.

The model runs in a persistent separate process and is loaded once per pilot
or batch call. It uses upstream model configuration, transforms, class mapping,
softmax and argmax, with seed 42, four CPU threads and one sequence per batch.
`device="cpu"` explicitly uses CPU (upstream's automatic MPS substitution is
not applied). Model diagnostics go to `worker.log`.

Calibrated tri-axial acceleration in g is linearly resampled to 30 Hz, matching
the reference adapter. Input has 900 samples per axis per 30-second epoch.
The fixed UTC epoch grid is independent of guider timing. Only supported full
epochs are inferred; no interpolation crosses nonfinite samples, nonwear or
timestamp gaps exceeding 1.5 times the median native sampling period (plus
one microsecond). Any nonwear overlap invalidates the entire epoch.

The LSTM now uses **the final VH2015-derived SPT for each night, with no
padding**, split further at missing/nonwear intervals. VH2015 first derives
SPT from its sustained inactivity bouts and the original guider; the raw
diary/HDCZA/lower-back guider bounds are not themselves the inference window.
Each guider uses its own VH2015 SPTs, so predictions may differ by guider.
The cohort fallback policy runs inference only for its selected diary and
HDCZA nights; it does not additionally infer alternative guiders for those nights.
Identical window sets share inference, and all guiders reuse the same prepared
acceleration. Only complete original 30-second epochs within the SPT are
scored: a VH2015 start at 00:40:15 gives a first epoch at 00:40:30. Context
restarts at every SPT boundary and gap; noon alone does not reset it.
No VH2015 SPT means no SleepNet inference or fallback window for that night.
Outside-window epochs are explicitly `outside_inference`, with missing labels
and probabilities; they are never relabeled wake. There are no PSG-dependent
crops, and the upstream sleep-window detector is not invoked.

This conditions SleepNet on VH2015 timing. When SleepNet sleep reaches an
input edge, that edge limits the onset/offset estimate; apparent agreement
with VH2015 is not independent validation of those timings.
Signal inputs and exported predictions retain aware UTC acquisition instants.
Naive historical silver requires raw-based reconstruction; localization is not
a repair. Rome defines diary and local calendar windows, including 23/25-hour
days. Ambiguous/nonexistent naive diary entries need explicit evidence. See
[the shared time contract](timestamp_normalization.md).

## Coverage and comparison outputs

Unknown time is never relabeled as wake. Metrics are computed even when the
derived SPT contains missing/nonwear epochs: TST sums scored sleep; WASO sums
scored wake. Unknown time adds neither wake nor awakenings. Awakening counts
require a directly observed, contiguous sleep-to-wake transition; longest
sleep/wake runs break at unknown time. Efficiency retains the existing
TST/elapsed-SPT definition. `sleep_efficiency_scored` additionally reports
TST/(scored sleep + scored wake).

`sleep_metrics_available=True` indicates that these metrics were computed.
`sleep_metrics_complete=False` and status `computed_from_scored_epochs` flag
incomplete coverage. `observed_tst`, `observed_wake`, `unscored_dur_in_spt` and
`prediction_coverage_fraction` remain available. Such nights can enter paired
comparisons if the existing SPT and wear rules pass; coverage remains visible.
No qualifying sustained boundary still means no SPT or nightly metrics.

The API `recompute_saved_subject_metrics(RUN_DIR, participant)` can recompute
metrics directly from verified saved predictions. This is read-only and requires
neither model inference nor access to native waveforms. It preserves the saved
inference context and flags historical runs. It retains algorithm-derived
boundaries; use `recalculate_common_spt` for the common-window analysis. The
current explorer reads the separately saved common-SPT metric tables directly.

Both algorithms additionally use the existing wear assessment: at least 85%
wear in the guider by default, with both guider/SPT fractions reported. The
notebook pairs by participant, visit, guider and original guider bounds, never
by classifier-derived onset/offset. Summary differences use nights eligible for
both algorithms under the wear and metric-availability rules; exclusions stay visible. Participant mean/median differences
require three paired nights by default. These measure algorithm agreement,
not PSG accuracy, and the per-night plots include repeated participant nights.

Each new run is isolated under `output_root/run_<UTC timestamp>_<suffix>`:

```text
manifest.json, inventory.csv, runtime.json, worker.log
subjects/<participant>/
    vh2015/                      Existing sleep output schemas
    sleepnet/                    Sleep outputs, raw epochs/probabilities/bouts
        sleep_sleepnet_epochs_<guider>.csv
        sleep_sleepnet_inference_windows_<guider>.csv
    vh2015_nightly.csv, sleepnet_nightly.csv
    complete.json                Hashes for safe reuse
nightly.csv                      Both classifiers, all nights and QC fields
paired_nights.csv                 Outer pairing and signed differences
participant_differences.csv       Mean/median differences on matched nights
difference_summary.csv            Counts and descriptive differences by guider
processing_failures.csv, saved_baseline_check.csv
```

Differences are always **SleepNet minus VH2015**. Saved production folders are
read only. The comparison includes sleep outputs only; it does not rerun
circadian/activity intensity or alter their production sleep windows.

The notebook Qt plot selects the saved epoch tables for the run's recorded guider
choices (or an explicitly selected source). Generic `sleep_sleepnet_epochs.csv` / raw-bout / boundary-bout outputs retain
the HDCZA-guided result for compatibility with the shared pipeline's primary
output. Use the guider-specific tables for diary and lower-back comparisons.
