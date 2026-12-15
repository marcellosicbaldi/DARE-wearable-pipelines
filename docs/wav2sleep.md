# Diary-bounded Empatica PPG sleep staging

Use `notebooks/run_wav2sleep.ipynb` for the DARE-FALLSPREDICT GP analysis.
The initial cohort is T0 participants with **at least one completed diary
night** and an available Empatica `ppg.parquet`. Only their completed nights
are inferred. No seven-night completion requirement is imposed.

## Environments and setup

The notebook uses this repository's Python 3.11 environment. The model runs in
a separate Python process configured by `inference_python`, initially the
existing `infraslow` conda environment. This is intentional: this repository
pins NumPy 1.26.4, while the pinned wav2sleep package requires NumPy >=2.3.1.
No dependency override or installation of this project into `infraslow` is needed.

From the repository root, with uv 0.12.23:

```bash
uv sync --locked --group notebook --inexact
.venv/bin/python -m ipykernel install --user --name dare-wearables --display-name "DARE wearables (Python 3.11)"
cp configs/wav2sleep.example.toml configs/wav2sleep.local.toml
```

`--inexact` retains optional packages already installed in the project
environment. Select **DARE wearables (Python 3.11)** in the notebook editor.
The notebook checks that its interpreter belongs to the repository `.venv`.
Set private absolute paths in the ignored local configuration. `output_root`
must be a separate analysis directory, not an existing sleep output folder.

The inference environment must contain
[wav2sleep source commit 278e30463c8149c4e6899b8784da492fec695bd9](https://github.com/joncarter1/wav2sleep/tree/278e30463c8149c4e6899b8784da492fec695bd9)
and its declared dependencies. `model_dir` must contain `config.yaml` and
`state_dict.pth` from
[checkpoint revision 8b6e46ab3ef6e3945282b81f631933c59db0b205](https://huggingface.co/joncarter/wav2sleep/tree/8b6e46ab3ef6e3945282b81f631933c59db0b205).
The existing source/checkpoint from the referenced hypnodensity analysis can
be reused. The worker checks the nine processing/model source hashes and both
checkpoint hashes before loading. It performs no implicit download or install.

## Notebook sequence

1. Load the private configuration and inspect the diary/PPG inventory.
2. Run preflight to verify the inference interpreter, pinned sources, checkpoint
   and model. This loads the model but does not read participant waveforms.
3. Choose `PILOT_SUBJECT`, or leave it `None` to select a participant with the
   most eligible diary nights. Run the pilot and inspect its coverage and plot.
4. Set `RUN_BATCH = True` and run the batch cell to process all eligible nights
   in the **same run directory**, reusing the pilot outputs.
5. Inspect the saved nightly audit and choose a participant to plot. Optionally
   set `SAVE_ALL_PLOTS = True` to save one figure per processed participant.

The notebook ships without outputs or private identifiers. It defaults to a
pilot; merely inspecting the inventory does not start the cohort batch.
To resume after reopening, set `RESUME_RUN_DIR` to the printed run directory.
Run manifests freeze the whole inventory, so extending pilot to batch requires
no configuration change. Leave `participant_ids = []` for the complete eligible
cohort; the notebook's pilot selector narrows only execution, not the run plan.

## Boundaries, sampling and missingness

- Diary `diary_start` and `diary_end` are the exact analysis bounds `[start, end)`.
  They are not intersected with inactivity-derived SPT, HDCZA or lower-back TIB.
  Diary information selects windows; it is not supplied as stage labels.
- Numeric participant IDs are normalized for matching, including leading zeros.
  Multiple source folders with the same normalized ID are rejected. Missing,
  invalid, duplicate and overlapping diary windows retain explicit audit reasons.
- Naive diary times use `timezone` (Europe/Rome by default). PPG must already
  contain aware acquisition instants; naive historical silver requires raw-based
  reconstruction under the [shared time contract](timestamp_normalization.md).
  The compatibility `ppg_timezone` setting cannot repair naive signal clocks.
  Aware times retain their instants. Internal processing and exports use UTC;
  plots use diary-local time. Ambiguous/nonexistent naive DST times are rejected,
  never guessed or shifted. Actual elapsed time is retained across DST changes.
- The source is raw 64-Hz Empatica PPG. There is no band-pass filtering or sign
  reversal: the VeritySense-specific filter in the reference does not apply here.
  Timestamp order, uniqueness, median cadence and finite values are checked.
- Any timestamp interval outside the native period's 2% tolerance (plus 1 us)
  splits a segment, as does any nonfinite sample. Missing time is never compressed
  or interpolated across. Segments need five minutes of complete 30-second
  epochs by default; this is a configurable analysis QC choice, not a claimed
  validated model threshold. Constant segments are excluded.
- All epochs share the exact diary-start origin. An epoch crossing a gap or
  missing edge receives no prediction. Final incomplete 30-second diary epochs
  remain in the export as `partial_diary_epoch`. Gray plot areas show these
  unsupported epochs, including entirely unavailable nights.
- Within each retained segment the pinned upstream routine linearly resamples
  the waveform to 1,024 samples per 30 seconds on its right-endpoint sample grid.
  It zero-pads to at least ten hours and applies the upstream noncausal global
  z-score once after padding, matching the reference preparation. The tiny
  endpoint outside observed sample support follows upstream zero filling.
  Predictions for padding-only epochs are discarded.
- A segment exceeding ten hours is padded to the next whole hour rather than
  truncated. Such diary nights carry `extended_length = true`; inspect them in
  the inventory. Entries above `max_window_hours` (24 by default) are excluded
  explicitly. The worker checks the full expected output length.

Probabilities are Wake, Light (N1+N2), Deep (N3), REM. No smoothing or probability
calibration is added. This is exploratory staging on wearable PPG; valid
timestamps and normalized probabilities do not establish PSG accuracy. No new
nonwear or PPG signal-quality classifier is introduced. Coverage means finite,
continuous data supporting the exported epochs.

## Outputs and resume

Each execution creates a fresh `run_<UTC timestamp>_<suffix>` under `output_root`:

```text
manifest.json                 Configuration, code/diary/model hashes and both environments
inventory.csv                 Every diary row, eligibility and exclusion reasons
night_summary.csv             Status, coverage and observed stage minutes
run_status.json               Latest status counts
worker.log                    Worker diagnostics
subjects/<subject>/<visit>/<night_id>/
    predictions.parquet       Exact UTC epoch/diary bounds, four probabilities and stage
    qc.json                   Counts, continuity, segment lengths and coverage
    complete.json             Input signature and output hashes
subjects/<subject>/hypnodensities.png    Saved by notebook plot cells
```

Stage minutes sum predicted, fully supported 30-second epochs only. They do not
estimate the missing portions of a night. Compare them with
`prediction_coverage_fraction`; do not interpret incomplete-night totals as
whole-night sleep duration or efficiency.

The model is loaded once per pilot/batch call and kept in one worker throughout
that call. Processing is sequential to bound memory. Waveform transfers use
temporary parquet files, removed after each night. Night failures are recorded
and processing continues; failed nights retry on resume. Successful results
are reused only when their completion signature and output hashes match.
Resume rejects changes to settings, code, diary contents, environment versions,
model identity or input file size/mtime. Raw multi-day PPG identity uses file
size/mtime rather than hashing every waveform file. Use a new run directory for
a changed plan. A run lock prevents two notebooks from writing the same run;
after a process crash, check its recorded host/PID before removing `.run.lock`.

Keep the mount, local config, model files and generated outputs available while
running. All subject/date-bearing results and notebook outputs remain private.

## Code organization and checks

Shared algorithms live in `dare_wearables.wrist.sleep_staging`: `diary.py`,
`ppg.py`, `wav2sleep_worker.py`, `pipeline.py`, and `plotting.py`. GP configuration
and folder matching live in `fallspredict_gp_pipeline.wrist.sleep_staging`.
The core imports no cohort package and imports no PyTorch into the notebook.

```bash
.venv/bin/python -m unittest discover -s tests -p test_wav2sleep.py -v
```

These tests use synthetic signals and a synthetic worker to check diary
selection, clocks/DST, missingness, probabilities, failure recovery and resume
integrity without running inference on participant data.
