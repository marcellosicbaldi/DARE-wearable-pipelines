# EmbracePlus AVRO to UTC Parquet

Run conversion before wrist calibration, sleep, circadian, activity, heart-rate or
HRV analysis. Raw input layout is
`bronze/<participant>/<visit>/Empatica/raw_data/v6/*.avro`.

Copy `configs/empatica_conversion.example.toml` to the ignored
`configs/empatica_conversion.local.toml`, set private paths and an explicit
participant/visit selection, and run `notebooks/process_empatica.ipynb` from the
repository root or notebooks directory. An empty participant list discovers all
bronze directories; use a small explicit selection for validation. Choose a new
versioned silver root, such as `silver_utc_v1`.

Output under `<silver_root>/<participant>/<visit>/Empatica/`:

| File | Contents |
| --- | --- |
| `acc.parquet` | x/y/z in g, native ACC cadence, aware UTC index |
| `ppg.parquet` | PPG, independent native cadence and aware UTC index |
| `temp.parquet` | temperature, native cadence and aware UTC index |
| `empatica_conversion.json` | source hashes, anchors, policy and conversion audit |
| `time_invalid_intervals.csv` | unresolved conflicting/overlapping support |

The implementation is in `dare_wearables.wrist.data_io`; GP imports forward to
these shared modules. Use `convert_empatica_recording` for one participant/visit,
`convert_empatica_avro_files` for an explicit raw subset, or
`convert_empatica_dataset` for a selected batch.

All records in each AVRO container are read. Each stream uses its own
`timestampStart` (UTC microseconds), native `samplingFrequency` and values. The
file-wide `timezone` field is audited, never added. ACC is not resampled onto PPG
at ingestion. Exact repeats collapse with an audit; conflicting values or
incompatible overlapping acquisition grids are excluded as unknown. Missing
observations and genuine recording gaps are not filled. See
[the shared time contract and audit commands](timestamp_normalization.md).

Streams with empty data, invalid frequencies or less than `min_duration_seconds`
(default four) are skipped and reported independently. ACC, PPG and temperature
must each have valid source observations for the output set. Missing optional EDA,
steps, tags or peaks do not prevent conversion. Nonfinite samples or malformed
records fail before publication.

All output files stage before replacement; a staging write failure leaves existing
files intact. Replacement is not a transaction across files if interrupted. The
report publishes last. Batch failures are returned per recording so other selected
recordings can continue. A complete normalized set is reusable only with a matching
policy and input signature. Replacing it requires explicit overwrite. Historical
naive output directories cannot be overwritten even with that option: use a new
root and regenerate dependent analyses there. Conversion does not run inference.
