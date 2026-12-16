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
