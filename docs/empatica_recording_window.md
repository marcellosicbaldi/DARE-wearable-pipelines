# Empatica recording window

Set the same `recruitment_tracker_path` in the sleep/circadian, heart-rate,
HRV, SleepNet comparison and Wav2Sleep configurations. This selects policy
`empatica-tracker-first-acc-168h-v1`. Omission retains historical unbounded
behavior for explicitly configured analyses; the whole-cohort handoff requires
the tracker for every stage.

The tracker uses sheet `Recruitment` with one header row after the title row,
participant column `codice pseudo partecipante`, and recording date column
`Data T0 reale` or `Data T1 reale` for the requested visit.

For each participant/visit:

1. Interpret the tracker recording date from midnight in Europe/Rome.
2. Find the first reconstructed UTC accelerometer acquisition sample on or
   after that instant. This sample defines `actual_start` for every stream.
3. Keep `[actual_start, actual_start + 168 elapsed hours)` in ACC, PPG and
   temperature before calibration, nonwear or downstream signal processing.

The end is exclusive. Recording gaps remain gaps and do not extend the window.
PPG and temperature never establish their own separate start. If recording
ends earlier, no observations are invented to reach the protocol endpoint.
Missing, duplicate or unknown tracker dates fail explicitly. Naive legacy
acceleration cannot establish this window and must be reconstructed first.

Across DST, this is always 168 elapsed hours; local clock differences can be
167 or 169 hours. Local calendar labels and diary interpretation remain in
Europe/Rome. The first valid day and the circadian `max_days` selection are
separate concepts and do not define the protocol acquisition window.

The AVRO converter continues to preserve full acquisition recordings. Existing
UTC Parquets need no reconversion for this analysis-window correction. Trimmed
data exist only within analysis; historical silver and completed analyses are
left in their versioned locations.

Sleep guiders and HRV SPTs are intersected with this window. Wav2Sleep keeps the
original diary 30-second grid, reads only observations inside the common window,
and leaves partial protocol-boundary epochs unscored. Model inference never
receives samples outside the window.

`recording_window.json` and recording/provenance metadata retain the UTC bounds,
tracker midnight, tracker content digest, anchor definition and window policy.
HR aggregation consumes the ACC-derived window from the HR outputs; it does
not start a second seven-day cap at tracker midnight or at the first HR estimate.
Tracker/window changes invalidate core HR/HRV caches, staged migration plans
and sleep-model run identities. Use a new analysis root when migrating an
existing unbounded run; keep old outputs for comparison.

## Native segments in heart-rate inference

HR policy `native-segments-beliefppg-v2` splits at gaps and short off-cadence
joins in either ACC or PPG before finding their common recording support.
Configured nominal frequencies must still match each stream's median cadence;
duplicate/backward timestamps and a genuinely wrong configured rate remain
errors. The existing cadence tolerance is unchanged (2%, plus 1 microsecond).

Independent acquisition grids can contain different sample counts over the same
interval. Pinned BeliefPPG 0.3.1 stacks ACC and PPG spectral features from
8-second windows stepped by 2 seconds. If their feature counts differ, HR trims
only the longer stream's unmatched trailing support to equalize those counts.
Inputs with equal counts are unchanged. Samples and timestamps are never
shifted, averaged, padded or interpolated. The configured minimum inference
length is checked after trimming; excluded support remains unpredicted.

Predictions retain their native PPG midpoint acquisition instants. Saved
`hr_portions.csv` records native/input bounds and counts, tail trimming and
prediction status. `hr_timing.json` records policy, window parameters and input
support. Both audits are verified by the HR completion marker, and changing the
HR time policy invalidates its cache. This policy does not alter sleep, HRV,
lower-back processing or full UTC acquisition Parquets. A staged migration
requires a new versioned analysis root when its frozen HR code changes.
