# EmbracePlus AVRO to silver Parquet

The conversion step prepares the inputs used by the existing wrist sleep,
circadian, activity, heart-rate and HRV workflows. It runs separately before
those analyses.

Copy `configs/empatica_conversion.example.toml` to the ignored
`configs/empatica_conversion.local.toml`. Set `bronze_root`, `silver_root`,
`participant_ids` and `visits`, then run `notebooks/process_empatica.ipynb`.
An empty participant list discovers all non-hidden directories in the bronze
root. The notebook runs from the project root or the notebooks directory.

Input layout:

```text
bronze/<participant>/<visit>/Empatica/raw_data/v6/*.avro
```

Set `raw_subdir` if the raw export uses a different version directory.
Output layout:

```text
silver/<participant>/<visit>/Empatica/
    acc.parquet                 x, y, z in g; DatetimeIndex
    ppg.parquet                 ppg; same DatetimeIndex as acceleration
    temp.parquet                temp; native-temperature DatetimeIndex
    empatica_conversion.json    counts, skipped records and conversion conventions
```

The notebook calls `convert_empatica_dataset` from
`fallspredict_gp_pipeline.wrist.data_io.empatica`. The implementation and the
`ReadEmpaticaAvro` reader live in `dare_wearables.wrist.data_io`; the GP
imports forward to those modules. For one recording use
`convert_empatica_recording`; for an explicit list of AVRO files use
`convert_empatica_avro_files`.

## Signal and timestamp conventions

The supplied process_empatica notebook and LG-SYNC read_avro_mod.py define the
baseline behavior. Digital acceleration counts are converted using the AVRO
physical/digital ranges. Acceleration is aligned to BVP/PPG separately within
each record: equal-frequency streams use nearest-start alignment with endpoint
padding; differing frequencies use the shared
`dare_wearables.common.resample_signal.apply_resample_empatica` helper.
The helper clips target times beyond the acceleration end; PPG is clipped to
that same grid when necessary. Temperature retains its original cadence.
The converter concatenates and sorts the records without filling between files.

The default reader adds each record's AVRO `timezone` offset to epoch seconds.
The converter writes **naive local datetimes**, preserving the original silver
format expected by downstream workflows. A local-time DST fold can create
duplicate timestamps; conversion rejects duplicates for review instead of
silently dropping samples. This conversion does not resolve DST ambiguity.
The low-level reader can retain UTC epoch seconds by receiving `tz_name`;
this option does not change the converter's local-time output contract.

## Validation and reruns

All records in each AVRO container are processed. Records with empty ACC/BVP,
invalid or zero sampling frequencies, or less than `min_duration_seconds`
(default four seconds) of either stream are skipped and reported. Duration uses
each stream's recorded frequency, replacing the notebook's fixed 64 Hz test.
Missing optional EDA, steps, tags or systolic peaks do not prevent conversion.
Temperature can be absent in individual records, but at least one valid
temperature stream is required for the three-file output set.

Malformed records, non-finite samples and duplicate timestamps fail conversion
before any Parquets are published. All three tables are written to a temporary
directory before replacing destination files. A write failure during staging
leaves existing Parquets intact. This is not a transaction across all three
destination files if the process is interrupted during replacement.

Existing complete output sets are skipped by the batch function unless
`overwrite = true`. Partial existing output sets are reported as failures;
review them and enable overwrite explicitly to replace them. Batch processing
continues after a recording failure and returns a status/reason for every
selected participant/visit. If all records are skipped, it writes no outputs
and returns the skip details. Replacing raw silver inputs requires rerunning
dependent analyses; this converter does not invalidate their saved results.

The resampling implementation moved from the lower-back utilities to the
shared common package without algorithm changes. Its original lower-back
import paths remain available for both cohort packages and the shared core.
