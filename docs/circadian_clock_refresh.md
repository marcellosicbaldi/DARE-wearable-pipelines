# Refresh L5/M5 local clock exports

Aware recordings use UTC acquisition instants for ordering and elapsed windows.
The L5/M5 start-clock outputs use `Europe/Rome`. Convert each selected daily
window start before extracting its clock hour, then apply the existing summary.
The policy identifier is `circadian-rome-clock-v2`. The shared implementation
applies to GP and Ravenna. Legacy naive input retains its supplied wall-clock
convention; it does not acquire an assumed timezone.

The historical aware-input implementation extracted UTC hours directly from the
minute index. This affected `L5TIME_num`, `M5TIME_num` and their formatted clock
fields. Selection, L5/M5 activity values, other circadian metrics and all other
domains are unchanged by this correction. A recording-wide one/two-hour
adjustment is insufficient across DST. Autumn's repeated local times remain
distinct acquisition instants; only their final clock labels can coincide.

## Saved-table GP extraction refresh

For an already completed GP mean/median extraction, create a private CSV
inventory with one row per participant having circadian results. Columns are
`subject`, `visit`, `minute_file`, `metrics_file`. Read IDs as strings. Each
minute file is the corresponding saved `circadian_1min_selected.csv`, and its
metrics file must be a hash-verified input of the parent extraction. Relative
paths resolve from the inventory. Recovery recordings can point to their own
saved minute roots. No participant IDs or local paths belong in Git.

Verify and plan:

```bash
python -m dare_wearables.aggregation.circadian_refresh \
  --parent-root /data/analyses/completed_gp_v1 \
  --inventory /data/config/circadian_minutes.local.csv \
  --output-root /data/analyses/completed_gp_v2
```

Add `--run` to publish the correction atomically. The command refuses existing
destinations and source/output overlap. There is no cache reuse across policies.
It verifies every parent artifact, requires exact participant coverage and
aware monotonic unique minute instants, and reproduces saved L5/M5 values and
UTC numeric start hours before computing Rome clock labels. A timestamp anomaly
or inconsistent evidence fails rather than sorting, interpolating or guessing.
The selected minute files are hashed at refresh time; the historical binding
is checked by reproducing the parent metrics, not claimed as an original
minute-file signature.

The new root contains both extraction alternatives, their aggregate tables,
corrected participant `circadian/<subject>/<visit>/circadian_metrics.csv`, a
field-change audit, source hashes and a refreshed manifest. Original manifests
and source audits are retained under `parents/`. Only the four timing cells
change in the six aggregate/extraction tables; all other cell strings, row
membership, columns and missingness are checked unchanged. Other copied
artifacts keep their original bytes. No raw files, calibration, signal/model
processing, gait inference or general domain reaggregation are invoked.

New full wrist runs use the corrected shared function. The dependent-run
signature includes source code, so changed implementations cannot reuse old
stage completions. Never relabel a historical completion or overwrite its
results; regenerate a versioned derivative or run root.

## Validation and adoption

Synthetic regressions cover winter/summer, spring's missing hour, each autumn
occurrence, a recording spanning DST, equivalent UTC/local indexes and legacy
naive behavior. Refresh tests cover strict source evidence, missing inventory,
invalid ordering, preservation and destination refusal. Review representative
real recordings and the field-change audit before pointing analysis notebooks
at the new version. The refresh preserves old participant support rules and
does not validate the underlying circadian methodology.
