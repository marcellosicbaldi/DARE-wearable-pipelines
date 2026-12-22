# Assemble a GP dataset from completed runs

`gp-assemble-dataset` publishes one GP/BO T0 dataset from verified saved wrist
summaries, a completed lower-back run, original clinical data and optional BO
FRAT-up files. It retains clinical-only and sensor-only participants and uses
the existing per-domain minimum-data rules and nightly diary-first/HDCZA fallback.
Mean and median sleep are alternative datasets, never stacked participant rows.
Ravenna data and its participant-specific exclusions are outside this command.

## Configure and run

Copy [the example configuration](../configs/gp_assembly.example.toml) to a private
`.local.toml`. Set the source locations and a NEW versioned destination. Paths
expand `~`; relative paths resolve from the configuration file's directory.

```bash
gp-assemble-dataset --config configs/gp_assembly.local.toml
gp-assemble-dataset --config configs/gp_assembly.local.toml --run
```

The first command verifies the sources and prints a plan. `--run` publishes the
dataset atomically after aggregation and integrity checks. The module entry
point works from a source checkout without reinstalling its console scripts:

```bash
PYTHONPATH=src python -m fallspredict_gp_pipeline.aggregation.gp_dataset \
  --config configs/gp_assembly.local.toml --run
```

Existing output roots and roots overlapping the source directories are rejected.
Failure leaves no published partial dataset. The command never changes source
tables, raw files, completion signatures or previously completed datasets.

## Inputs and verification

The wrist root must contain `sleep_policy_refresh.json`, with a completed
`sleep-bounded-unknown-v4` derivation and hashes for its saved outputs. Its
`aggregation/T0` contains the selected mean/median sleep tables, HR, HRV,
activity, sleep assumption audit and sleep aggregation metadata. The current
study requires the saved 85% wear filter over the guider window. The command
also requires the hashed `sleep_T0_wear_qc.csv` nightly table. It selects one
eligible SPT per Rome noon-to-noon night before pooling observations and
applying the three-night minimum separately to each primary sleep metric.
`audits/selected_sleep_nights.csv` and `audits/sleep_night_selection.csv`
record the chosen source and every duplicate/conflict decision.
The command
uses the recorded missing-time options; it does not change those options or
recompute sleep metrics. A different sleep policy requires an explicit upstream
refresh first. Missing domain rows stay missing after the outer join.

The lower-back run must have a completed run status, frozen plan/hash and
recording completion manifests. Failed/unfinished recordings must be resolved
first; skipped recordings remain explicitly counted in the assembly manifest.
Only completed recordings' verified daily/bout/status/manifest files may enter
gait aggregation. Acquisition time remains UTC under the recorded
`italian-setup-fixed-v1` clock assumption and official
`mobgap-ionescu-trust-gravity-v1` processing. No offset is inferred by assembly.

Gait summaries are reaggregated from saved daily and per-bout tables using the
existing study support rules. Defaults are >16 estimated wear hours/day,
10 usable bouts for averages, 20 for P90/CV, and three supported days per quality
metric. These are configurable study settings, not validated Mobilise-D
thresholds. Gait detection, reorientation, calibration and model inference are
never invoked. The 16-hour default also checks that gait amount/QC matches the
completed run's basic summary before final minimum-day masking.

The clinical file uses the shared GP clinical/follow-up mapping. Original gait
metadata must match the frozen lower-back plan: use `gait_metadata_csv` if the
clinical export has subsequently gained follow-up rows or other updates. BO
FRAT-up files are selected by their standard T0 names; omit `fratup_dir` to
disable those external imports. Raw clinical event fields remain in audit files,
separate from the analysis table. Existing clinical mapping limitations stay in
the mapping and codebook-issue audits.

All consumed files have source hashes and stat identities. These are rechecked
before publication. The manifest also records configuration, package versions
and source-code hashes, so installed wheels do not need a Git checkout to
produce provenance. Bronze files are not reread or needed by this assembly step;
the recorded acquisition identity and derived-output completion hashes are kept.

## Outputs

- `dataset/fallspredict_bologna_T0.csv`: primary mean-sleep GP dataset.
- `dataset/fallspredict_bologna_T0_sleep_median.csv`: median-sleep alternative.
- `aggregation/T0/overall_T0_sleep_<method>.csv`: sensor-only alternatives.
- `aggregation/T0/gait_T0_quality_qc.csv`: metric/day bout support and reasons.
- `audits/selected_sleep_assumptions.csv`: observed-only and assumed support for
  each participant's chosen source, separately for each sleep alternative.
- `audits/domain_membership.csv`, per-method column coverage, source-file audit
  and original clinical mapping/follow-up audits.
- `combined_gp_manifest.json` and `validation.json`: derivation and checks.

Only requested sleep alternatives are generated. Final rows with a selected
sleep source retain the time-support policy, configured missing-time cap and
assumption flag, assumed-sleep night count and total assumed minutes. Those
fields describe the source summary; they do not supply wear evidence. Missing
observations remain `NaN`. Keys are `group`, `subject`, `visit`; read IDs as
strings to retain leading zeros:

```python
from pathlib import Path
import pandas as pd

root = Path("~/dare-data/analyses/released_gp_dataset").expanduser()
dataset = pd.read_csv(root / "dataset/fallspredict_bologna_T0.csv",
    dtype={"group": "string", "subject": "string", "visit": "string"})
assert not dataset.duplicated(["group", "subject", "visit"]).any()
```

For a release, retain the exact dataset manifest, private configuration, package
commit/version and parent roots. Point analyses at that versioned dataset.
Merging a code change does not recreate or relabel already completed data.

For completed aware-input datasets with the historical UTC-hour L5/M5 clock
exports, use the [saved-minute clock refresh](circadian_clock_refresh.md) to
publish a new version while retaining all other measurements and both original
extractions.

## Refresh an existing extraction from saved VH2015 nights

Use a new output root. This command preserves source-specific summaries and
every non-primary cell, including clinical, HR, HRV, circadian and gait values.
It changes primary sleep summaries and their contribution/support metadata.
The earlier wear, timestamp, SPT and bounded missing-time policies are verified
and retained. No raw signal processing or inference runs.

```bash
python -m dare_wearables.aggregation.sleep_night_refresh \
  --parent-root /data/gp_v3 --nightly-root /data/saved_vh2015 \
  --output-root /data/gp_v4 --sleepnet-run /data/completed_sleepnet_v3
# Repeat with --run to publish after inspecting the plan.
```

The optional SleepNet audit lists every selected SPT and whether an exact
completed inference context exists. Merely overlapping coverage cannot replace
inference over a different SPT because model context changes. Reuse additionally
requires the same recorded signal/calibration/model identities. Subjects with
fewer than three selected nights are listed separately from work needed for
supported primary analyses. The command never launches inference or changes
the existing SleepNet run.
