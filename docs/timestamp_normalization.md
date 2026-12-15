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

## McRoberts evidence and uncertainty

The [manufacturer's MoveMonitor manual](https://www.mcroberts.nl/movemonitor-user-manual)
describes DP7 setup and recording start but does not establish a UTC/local/fixed
offset convention for these recordings. The primary
[OMX header definition](https://github.com/openmovementproject/openmovement/blob/master/Software/AX3/omconvert/omdata.h)
and [OMX decoder](https://github.com/openmovementproject/openmovement/blob/master/Software/Analysis/Matlab/OMX_readFile.m)
encode calendar fields, fractional seconds, signed sample-index offsets, sampling
rate modifiers and sequence counters. The examined OMX metadata contains no
usable timezone evidence. A CWA-specific field must not be attributed to OMX.

Consequently, McRoberts defaults to `clock_basis = "unresolved"` and reports
uncertainty before calibration or alignment. Monotonicity, nominal 100 Hz cadence,
or a one-hour jump cannot establish the absolute clock convention. Obtain a
recording-specific setup/export clock log, independent UTC anchor, or vendor
confirmation before choosing a basis. Do not copy an Empatica correction.

The permitted evidence-backed bases are `utc`, `fixed_offset` (signed minutes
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

For a verified recording, set the following in a **private** cohort configuration:

```toml
[lower_back.timestamps]
policy = "quarantine_bad_anchors" # only when that recovery policy is appropriate
clock_basis = "fixed_offset"
utc_offset_minutes = 60          # example only; supply verified recording evidence
clock_evidence = "Reference to the deployment clock log for this recording"
duplicate_policy = "reject"
```

Do not apply one recording's evidence to an entire cohort without verification.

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
    "clock_basis": "utc",
    "clock_evidence": "REPLACE_WITH_VERIFIED_RECORDING_CLOCK_EVIDENCE",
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
gait/nonwear results. Unresolved clocks fail explicitly. Manufacturer/deployment
evidence remains necessary for patient McRoberts absolute timing.

## Caches, outputs and regeneration

Shared completion signatures include the timestamp policy; conversion signatures
also identify raw files and conversion settings. A matching policy/input signature
is required to reuse normalized Parquets. Legacy conversion outputs are immutable
even with `overwrite=True`; choose a new versioned root. No command above changes
raw files or existing completed outputs.

Use new silver and analysis roots. Rebuild calibration, alignment, nonwear, sleep
guiders/classifiers and predictions, circadian/activity, HR/HRV, lower-back
posture/TIB/gait (after its clock is verified), daily/cohort aggregates and
cross-device joins for affected or unverified inputs. Old prediction labels cannot
in general be repaired with one timestamp shift. Calendar-dependent outputs may
change even where sample instants were already correct. Existing completed results
remain available for comparison; they are not proof of correct acquisition time.

Focused synthetic tests cover both DST transitions, repeated local instants,
round trips, strict diary interpretation, native cadence and independent starts,
duplicates/overlaps, real gaps, restarts, stream alignment, unknown support,
calendar boundaries, elapsed protocol limits and cache invalidation. Representative
validation should precede any full cohort rerun; these commands never launch one.
