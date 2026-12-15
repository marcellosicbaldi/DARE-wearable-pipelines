# Acquisition time and DST

Timestamp policy: `utc-acquisition-v1`. Apply it before calibration, alignment,
nonwear, sleep, circadian, posture/TIB, gait or cardiac analysis.

## Time contract

- Signal indices and saved interval/prediction timestamps are timezone-aware
  UTC instants. Ordering, alignment and durations use these instants.
- Diaries, local dates, display and noon-to-noon sleep windows use Europe/Rome.
  A local calendar day/window can contain 23 or 25 elapsed hours. A protocol
  limit of 168 hours always means 168 elapsed hours.
- Repeated autumn wall times retain both UTC instants. A naive diary time in a
  repeated or nonexistent hour needs an explicit offset or independent evidence;
  the pipeline raises rather than inferring a fold or shifting the entry.
- Native stream cadence, source anchors, restarts and genuine gaps are retained.
  Missing/conflicting support is unknown, with no synthetic observations.
  Sleep summaries mark incomplete support and withhold wake/awakening metrics
  that would otherwise interpret a gap as wake.

Naive historical silver cannot be repaired by localization alone. A monotonically
increasing series can still have a wrong offset. Reconstruct from raw inputs and
audit successful recordings as well as previous failures.

## Empatica evidence and reconstruction

The [Empatica raw-data specification](https://manuals.empatica.com/ehmp/careportal/data_access/v2.7e/en.pdf)
defines per-stream `timestampStart` in UTC microseconds and `samplingFrequency`.
The converter uses an integer UTC anchor plus rounded native sample offsets in
nanoseconds. It never adds the file-wide `timezone` field. That field is retained
in provenance and compared with the Rome offset at the acquisition instants.

Representative exact raw-to-silver waveform matches confirmed errors of +1 hour
before the spring transition and -1 hour before the autumn transition. Another
previously completed recording also contained -1 hour errors. Offsets can vary
inside a recording, so neither a single recording-wide shift nor localizing the
saved wall times is a general correction.

ACC, PPG and temperature retain independent acquisition grids. ACC values remain
in g. Analysis alignment occurs downstream. The historical resampling helper now
lives in `dare_wearables.common.resample_signal`; previous import paths forward
to it. Optional low-level ACC-to-PPG alignment remains available for retrospective
waveform comparison, not for normalized ingestion.

Duplicates are classified per stream. Equal observations at an identical UTC
instant collapse and are counted. Conflicting candidates are all excluded with
their source records and half-open unknown interval. Overlapping raw supports
with different sample grids are also excluded as unresolved; they are not
interleaved. Independent, established acquisition anchors allow files to be
ordered, while backward source arrivals remain in the audit. No conflict averaging
or missing-sample interpolation is performed.

Each new recording directory contains aware UTC Parquets,
`empatica_conversion.json` (source paths, sizes, SHA-256, native anchors,
frequencies, skipped streams, offset diagnostics, duplicate decisions and policy)
and `time_invalid_intervals.csv` for excluded support. Genuine source gaps are
preserved in the indices/anchor ledger and downstream gap audits.

## McRoberts study clock policy

The [manufacturer's MoveMonitor manual](https://www.mcroberts.nl/movemonitor-user-manual)
describes DP7 setup and recording start but does not establish a UTC/local/fixed
offset convention for these recordings. The primary
[OMX header definition](https://github.com/openmovementproject/openmovement/blob/master/Software/AX3/omconvert/omdata.h)
and [OMX decoder](https://github.com/openmovementproject/openmovement/blob/master/Software/Analysis/Matlab/OMX_readFile.m)
encode calendar fields, fractional seconds, signed sample-index offsets, sampling
rate modifiers and sequence counters. The examined OMX metadata contains no
usable timezone evidence. A CWA-specific field must not be attributed to OMX.

The accepted study policy is **Italian time at setup, then a fixed device-clock
offset**. McRoberts now defaults to `clock_basis = "italian_setup_fixed"`.
This is a documented study assumption, not a manufacturer-confirmed clock fact.
The offset is chosen once per recording: +60 minutes for a winter setup or +120
for a summer setup. All samples, both sensor streams and quality-event intervals
are converted to aware UTC using that constant offset before alignment and
calibration. Rome conversion then produces the spring skip and both autumn
occurrences naturally. Counter resets do not themselves select a new offset.

A recording-specific setup manifest is preferred, especially for scheduled
starts across DST. Without one, `allow_recording_start_proxy = true` explicitly
uses the first sensor sample of the **whole file**, including for bounded reads
after DST. Provenance records the proxy, source identity, original packet,
checksum, setup instant, chosen offset and `basis_status = "assumed_study_policy"`.
Using recording start as a proxy additionally assumes setup and first sample
occurred in the same Rome UTC-offset period; this is also recorded in provenance.
Ambiguous/nonexistent setup proxies, year-2000 resets and invalid initial packets
reject processing. They are never shifted or skipped to find a convenient anchor.

The other permitted evidence-backed bases are `utc`, `fixed_offset` (signed minutes
east of UTC), and `europe_rome_wall`. The latter strictly rejects ambiguous or
nonexistent times; it cannot resolve an autumn fold by inference. A fixed-offset
clock remains fixed across DST. No drift correction or line fit is applied.

The independent `strict` and `quarantine_bad_anchors` policies retain their
existing checks. Quarantine still requires its narrowly recognized packet,
checksum, counter and short-anchor pattern. Positive gaps and sequence restarts
are handled as discontinuities, not DST. Continuous observed segments bound
nonwear, respiration and gait processing. See
[the existing timestamp-quality policy](lower_back_timestamp_quality.md).
The strict duplicate default remains rejection. Explicit `exclude_conflicts`
can classify nondecreasing repeated instants per stream after a clock is verified;
backward packet sequences still reject rather than being sorted away.

Set the study policy in a **private** cohort configuration (both cohorts use the
same reader):

```toml
[lower_back.timestamps]
policy = "quarantine_bad_anchors" # only when that recovery policy is appropriate
clock_basis = "italian_setup_fixed"
allow_recording_start_proxy = true
# setup_manifest = "/absolute/path/to/new_clock_audit/setup_manifest.json"
duplicate_policy = "reject"
```

To require actual setup metadata, set `allow_recording_start_proxy = false` and
supply a manifest. A supplied manifest must contain every requested source;
missing entries do not fall back to proxies. Entries bind absolute source paths,
size and modification time, with optional full-file SHA-256. A reserved
`setup_source = "recording_start_proxy"` remains a proxy even inside a manifest.
Setup times must precede the recording; aware setup instants can resolve a fold.
An explicit `clock_basis = "unresolved"` remains available to reject unknown clocks.

Generate a read-only inventory for an explicit source selection:

```bash
python scripts/inspect_mcroberts_clock.py \
  --sources /absolute/path/to/first.OMX /absolute/path/to/second.OMX \
  --output /absolute/path/to/new_clock_audit
```

This reads initial packet headers only and writes a setup manifest plus failures.
It performs no signal analysis. `--setup-manifest` supplies known setup times;
`--require-setup` disables proxies; `--hash-sources` adds full-source SHA-256.
The JSON shape is `{"schema": 1, "recordings": [...]}`. Each entry requires
`source`, `size_bytes`, `mtime_ns`, `setup_time` (ISO, naive Rome or aware) and a
nonempty `setup_source`. Optional `source_sha256` is checked when supplied.
Do not label a recording-start proxy as a measured setup time.

## Read-only audit and selected reconstruction

Run from the repository root in the project environment. All destinations below
must be new directories. Substitute your private roots and selected identifiers.

```bash
python scripts/audit_timestamps.py \
  --bronze-root /absolute/path/to/bronze \
  --silver-root /absolute/path/to/legacy_silver \
  --output /absolute/path/to/validation/metadata_v1

python scripts/audit_empatica_silver.py \
  --bronze-root /absolute/path/to/bronze \
  --silver-root /absolute/path/to/legacy_silver \
  --participants 900001 --visit T0 \
  --output /absolute/path/to/validation/waveforms_v1

python scripts/reprocess_timestamps.py empatica \
  --bronze-root /absolute/path/to/bronze \
  --participants 900001 --visits T0 \
  --max-files 3 \
  --output-root /absolute/path/to/validation/empatica_subset_v1
```

The first command audits all discoverable recordings' silver schemas and bounded
first/last AVRO anchors and OMX headers/packets. It is not an exhaustive waveform
or packet audit. The second streams every selected silver table to classify
duplicates and tests exact waveform offsets at selected raw anchors around DST
and recording endpoints. A sampled zero shift does not prove the entire recording
is correct; constant/periodic waveforms may have several matching candidates.
Inspect all candidates and errors. The last command reconstructs an explicit,
bounded selection only. Remove `--max-files` for a selected full recording after
review. It does not run inference or other analyses.

Alternatively use [the conversion notebook](../notebooks/process_empatica.ipynb)
with a new `silver_root` and explicit private participant selection.

For McRoberts, first use the read-only `scripts/inspect_omx_timestamps.py` audit
described in the timestamp-quality guide. A bounded UTC decode additionally needs
a private JSON clock manifest, tied to the exact source SHA-256:

```json
{
  "source_sha256": "REPLACE_WITH_SOURCE_SHA256",
  "timestamps": {
    "policy": "strict",
    "clock_basis": "italian_setup_fixed",
    "allow_recording_start_proxy": true,
    "duplicate_policy": "reject"
  }
}
```

```bash
python scripts/reprocess_timestamps.py omx \
  --source /absolute/path/to/recording.OMX \
  --clock-manifest /absolute/path/to/private_clock_manifest.json \
  --packet-start 0 --packet-limit 2000 \
  --output /absolute/path/to/validation/omx_subset_v1
```

This writes bounded aligned UTC observations and provenance, not full-recording
gait/nonwear results. The accepted clock assumption and any proxy remain explicit
in output provenance. Unresolved clocks and invalid setup anchors still fail.

## Caches, outputs and regeneration

Shared completion signatures include the timestamp policy; conversion signatures
also identify raw files and conversion settings. A matching policy/input signature
is required to reuse normalized Parquets. Legacy conversion outputs are immutable
even with `overwrite=True`; choose a new versioned root. No command above changes
raw files or existing completed outputs.
McRoberts production runs also require a fresh output root or a matching
`.mcroberts_clock_policy.json` owner record. Existing unowned silver roots are
rejected before analysis. Setup-manifest contents (not just their path) enter
nonwear signatures, annotation caches and frozen full-run plans; a changed
manifest requires a new output root/run. Annotation caches use aware UTC and
Roman diary interpretation, and reject old naive caches.

Use new silver and analysis roots. Rebuild calibration, alignment, nonwear, sleep
guiders/classifiers and predictions, circadian/activity, HR/HRV, lower-back
posture/TIB/gait under the selected clock policy, daily/cohort aggregates and
cross-device joins for affected or unverified inputs. Old prediction labels cannot
in general be repaired with one timestamp shift. Calendar-dependent outputs may
change even where sample instants were already correct. Existing completed results
remain available for comparison; they are not proof of correct acquisition time.

Focused synthetic tests cover both DST transitions, repeated local instants,
round trips, strict diary interpretation, native cadence and independent starts,
duplicates/overlaps, real gaps, restarts, stream alignment, unknown support,
calendar boundaries, elapsed protocol limits and cache invalidation. Representative
validation should precede any full cohort rerun; these commands never launch one.

## Reviewing completed lower-back pilots

GGIR exports must retain UTC in both `win_start` and `win_end`; NumPy datetime64
alone cannot preserve that metadata. TIB QC/valid tables always include
`observed_hours_night`, `time_invalid_hours_night` and `observed_frac_in_tib`,
including recordings with no gaps and empty tables. These coverage fields use
the existing TIB QC endpoint convention and do not change wear/TIB decisions.

For a completed UTC pilot produced before these export fixes, write a separate
metadata-only derivative:

```bash
python scripts/reexport_lower_back_time_metadata.py \
  --run /absolute/path/to/completed_full_run \
  --output /absolute/path/to/new_metadata_derivative_v1
```

The command verifies parent completion/output hashes and source stat identities.
It restores GGIR timezones only when every sample boundary matches a saved aware
UTC respiration feature. It adds coverage from saved observation flags, or from
frozen single-segment QC with no invalid intervals when that grid was not saved.
It rejects contradictory/missing anchors and discontinuous inputs without a
saved observation grid. Scientific columns and numeric timestamp values remain
unchanged. The new `metadata_derivative.json` records corrections, source hashes,
clock assumptions and links to the parent's unknown intervals. It is not a new
full pipeline completion; original files and manifests remain immutable.

Then compare representative wrist/back movement using the pilot's exact clock
policy, before/after each transition and across its night:

```bash
python scripts/compare_wrist_lower_back_dst.py \
  --pilot-run /absolute/path/to/completed_full_run \
  --wrist-root /absolute/path/to/acquisition_utc_wrist_root \
  --recording 900001:T0:2025-03-30 \
  --output /absolute/path/to/new_movement_comparison_v1
```

The invented identifier is an explicit selection, not a cohort default. At most
four recordings are accepted. Wrist input must retain native acquisition UTC.
McRoberts decodes only the requested night and bounded 08:00–14:00 windows on the
preceding and transition dates. Plots show per-second native norm ranges with
Rome labels on an elapsed UTC axis, preserving both autumn hours. Saved norm
summaries retain UTC and missing bins remain unknown; no signal is interpolated.
Diagnostic correlations compare zero and +/- one-hour shifts on the same
observed support. They never choose/apply a clock correction and do not establish
absolute synchronization, actual setup time or absence of clock drift.
If the preceding day lacks wrist support, explicitly select an earlier day with
`SUBJECT:VISIT:YYYY-MM-DD:2` (or `:3`). Keep the original missing-support audit;
choose the comparison day by data availability, not correlation strength.

Processing-source changes invalidate resume of an old frozen run as intended.
Keep its original snapshot for historical verification; create a new run for
future scientific processing with the revised code. Review metadata derivatives
separately rather than editing the old run plan or declaring a new full rerun.

## Production integration

Prepare the release in a separate `codex/timestamp-production` worktree based on
freshly fetched main. Preserve source, SleepNet and DST checkouts, including
executed/private notebooks. Review commits distinguish ingestion/resampling,
SleepNet, optional wav2sleep, cardiac support, dependency metadata, the shared
UTC migration and selected Empatica orchestration. The shared UTC change touches
these consumers, so those commit boundaries are not independent release tags.
Merge the compatible stack only after representative end-to-end validation.
Portable notebook templates and example configurations belong in Git; private
configurations, source data, executed review notebooks and validation results do
not. Reprocessing and switching production data roots are separate from a code
merge. A code integration does not promote subset aggregates to cohort results.
