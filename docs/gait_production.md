# Production gait: Ionescu and trust_gravity

Timestamp normalization is already part of main. This gait migration adds a
separate processing policy, `mobgap-ionescu-trust-gravity-v1`, on top of
`utc-acquisition-v1`. Existing scientific outputs remain historical results;
write the new method into new run directories and regenerate downstream gait
aggregates consistently across all subjects after release validation.

## Processing paths

The upstream gait path receives native calibrated accelerometer and gyroscope
signals, the final wear mask and aware UTC sample indices. It detects sequences
with GsdIonescu, applies the official per-sequence trust_gravity reorientation,
and runs the official Healthy/Impaired pipeline. No internal episode correction
or local stride-edge exclusion is applied to gait. Unresolved upstream
orientation is retained and exported as uncertainty; it does not become zero
walking, wake or nonwear.

Posture/TIB receives a separate episode-corrected copy, preserving its existing
algorithm. Gait-only upstream runs do not run the internal episode correction.
Explicit `engine = "legacy"` remains available for historical reproduction.
There is no automatic legacy fallback.

Native cadence, recording gaps, packet/restart segment boundaries and wear
intervals remain intact. Analysis days follow Europe/Rome, including 23/25-hour
DST days. The protocol limit remains 168 elapsed hours. Exported interval and
contact instants retain UTC timezone information.

## Separate environments

The study environment retains its locked dependencies, including MobGap 1.0
and pandas 2.3.3. It performs ingestion/preprocessing and the existing study
aggregation. A separate worker runs the reviewed upstream commit
`e520f335aaa56d5e32c7ad0979825275a9ddccf2`, including its newer pandas dependency.
The package reports 1.2.0, but the published 1.2.0 release alone does not
reproduce these results.

Create a separate Python 3.11 environment and install the full worker pins:

```bash
python3.11 -m venv "$GAIT_ENV"
"$GAIT_ENV/bin/python" -m pip install -r requirements-gait-worker.txt
export DARE_GAIT_PYTHON="$GAIT_ENV/bin/python"
```

The worker does not need the study environment's site-packages. The bridge
loads this repository's installed wheel or source package in the worker.
It verifies scientific dependency versions and the complete reviewed MobGap
source/model asset tree, rather than trusting its version string. The run
records both the source tree digest and the full worker package inventory.

## Full lower-back command

Copy the production configuration example and set private absolute paths.
The gait settings are:

```toml
[lower_back.gait]
engine = "mobgap_trust_gravity"
worker_python = "~/dare-envs/gait/bin/python"
```

`worker_python` can be omitted when DARE_GAIT_PYTHON is set. Older configurations
without a gait section select the new engine and require this environment;
choose legacy explicitly to reproduce the previous pipeline.

Use the existing inventory/resume launcher from the study environment:

```bash
python scripts/run_lower_back_dataset.py --config "$CONFIG" --inventory-only
python scripts/run_lower_back_dataset.py --resume "$NEW_RUN"
```

The first command validates and freezes the worker identity without running
sensor analysis. Resume rejects changes to the worker, gait policy, timestamp
policy, setup manifest, core sources, metadata or raw source identity. Existing
completed outputs remain separate; the launcher owns only its new run folder.

## Gait-only command on verified preprocessing

For validation or reprocessing, use an existing **verified** native calibrated
sensor-frame Parquet with a UTC DatetimeIndex. Required columns are acc_x/y/z
in m/s2, gyr_x/y/z in deg/s, boolean wear, and time_segment when a recording
contains packet/restart discontinuities. Do not pass an episode-corrected file.
Calibration and wear must correspond to the same samples and timestamp policy.
The worker never fits calibration or nonwear or repairs uncertain clocks.

Provide a metadata JSON with subject, cohort, sensor_height_m,
participant_height_m, time_policy=`utc-acquisition-v1`,
orientation_basis=`calibrated_sensor`, acceleration_unit=`m/s2`,
gyroscope_unit=`deg/s`, and protocol_hours (at most 168). Include source and
preprocessing identities in provenance. The native input file is SHA-256 hashed.

```bash
python -m dare_wearables.lower_back.gait.production \
  --input "$PREPARED_PARQUET" --metadata "$METADATA_JSON" \
  --worker-python "$DARE_GAIT_PYTHON" --output "$NEW_GAIT_FOLDER"
```

The command refuses an existing output folder. It publishes only after worker
integrity checks and study aggregation succeed, and rechecks input/environment
identity before publication. Partial worker results stay unpublished.

## Outputs and study conventions

The existing per_wb, day_aggregation, walking_bouts_datetime and gait_status CSV
schemas remain available. Amounts retain the study's contact-count convention;
quality summaries retain existing plausibility masks and support requirements.
Native upstream counts are retained separately in Parquet for audit.

The native directory contains bouts, retained strides, detected contacts,
sequence orientation QC and bout orientation QC as Parquet, plus daily coverage.
All dated intervals retain aware UTC instants. Bouts/sequences use observed
sample coordinates within the local day; strides/contacts retain continuous
segment coordinates, identified by day and segment. Unknown orientation remains
explicit. An observed segment with no walking has zero amount; a day with no
eligible continuous wear has unknown amount.

gait_manifest.json records the gait/time policies, input hash, metadata,
worker environment, implementation hashes and output hashes. Full-run manifests
cover these outputs and the preceding timestamp/nonwear/posture processing.

Before merging, compare the actual production command against all eight saved
trust_gravity pilot recordings, including native intervals, QC and daily study
aggregates. Run the core regression suite and the worker integration checks in
both CI platforms. Promote code and cohort data as separate steps; retain old
outputs and the previous release for rollback.
