# Sleep summaries under a bounded missing-as-sleep assumption

Policy `sleep-bounded-unknown-v4` assumes unknown time within an existing sleep
period (SPT) is sleep when cumulative unknown time is **at most 3,600 seconds
(one hour), with no percentage cutoff**. The limit is inclusive and applies to
the union of all unknown intervals in the SPT, rather than to each gap separately.
This is the chosen study assumption, not observed sleep or a validated standard.

Configure `[empatica_sleep.missing_time]` or `[sleepnet_comparison.missing_time]`:

```toml
max_seconds = 3600.0
assume_missing_sleep = true
```

Remove any existing `max_fraction` entry to disable the percentage cap. Python
entry points accept `SleepMissingTimeOptions`; `max_fraction=None` disables that
cap. Explicit numeric fractions remain supported for historical reproduction.
`assume_missing_sleep=false` retains observed-only point estimates under the
chosen cap. To reproduce the earlier three-minute rule, also set
`max_seconds=180.0`. Setting `max_seconds=0` masks gap-sensitive metrics whenever
any time is unobserved. Frozen historical run configurations are not edited.

## What the assumption changes

For an eligible SPT with unknown support:

- TST is observed sleep plus unknown seconds; WASO is observed wake only.
  TST plus WASO equals elapsed SPT duration.
- Sleep efficiency uses that assumed TST over elapsed SPT duration.
- Longest bouts, awakening counts and fragmentation use the completed summary
  sleep/wake partition. Assumed sleep can bridge observed sleep or split an
  observed wake interval. These continuity estimates are assumption-based too.

VH2015 uses its assigned native SIB bouts. SleepNet uses its scored sleep/wake
epochs, adding unreturned/unscored model support to the unknown-time union.
The assumption changes summaries only: source samples, SIBs, raw prediction
labels, diary/SPT boundaries and cardiac input windows are unchanged. Unknown
time remains unknown acquisition support and supplies no wear evidence.
The independent 85% wear and three-night cohort rules still apply.

Every row retains `observed_tst`, `observed_wake`,
`observed_longest_sleep_bout`, `observed_longest_wake_gap`,
`observed_n_awakenings` and `observed_sleep_efficiency`, along with unknown
seconds/fraction, maximum gap, interval count, observed support and duration
bounds. `assumed_sleep_seconds` records the amount added to summary sleep;
`sleep_point_estimate_basis=missing_as_sleep` identifies the assumption.
`sleep_missing_assume_sleep`, the cap and policy identify the configured rule.
Fully observed nights retain their existing values exactly.

With more than one hour unknown, no seconds are assumed asleep. WASO,
awakening, efficiency and fragmentation point estimates remain unavailable;
observed TST and duration bounds remain descriptive. The rule does not create
or extend an SPT when no sleep period was found. All intervals are half-open
UTC instants; Rome diary interpretation and both autumn occurrences remain
intact. A DST night can span a different elapsed duration from its wall clocks.

SleepNet prediction coverage and completeness retain the original missing
support. A summary assumption never turns an unscored epoch into a model
prediction. Source/configuration identities protect caches across policies.

## Refresh completed VH2015 summaries

`scripts/refresh_sleep_time_support.py` reconstructs summaries from saved SIB
bouts and unknown-time evidence, copies the saved tables to a new root, verifies
hashes and records the derivation. It never recalibrates signals or invokes
sleep, HR, HRV or gait processing. Existing/overlapping destinations, naive
interval timestamps and missing source evidence are rejected.

```bash
python scripts/refresh_sleep_time_support.py \
  --source-root ~/dare-data/analyses/previous/wrist \
  --output-root ~/dare-data/analyses/sleep_missing_as_sleep1h_v1/wrist \
  --summary-only --max-unknown-seconds 3600 --assume-missing-sleep \
  --participant-ids 900001
```

The saved-summary command supports VH2015. SleepNet applies the same policy in
the live shared pipeline using its guider-specific scored epochs.
`--summary-only` publishes the saved sleep tables, assigned bouts,
unknown/nonwear evidence, recording metadata/window and available circadian
metrics needed for aggregation. Large epoch tables remain in immutable parent
locations. Without that flag the command retains its full-folder-copy behavior.
No-SPT recordings may lack a bout table; an SPT without assigned bouts is rejected.

Rebuild sleep exports from the new root. With wear QC enabled,
`gp-aggregate-sleep` also writes `sleep_T0_assumptions.csv`, with assumed amounts
and observed-only mean/median TST and WASO over the same wear-valid nights.
Nightly detail remains in `sleep_T0_wear_qc.csv`. These audit exports do not
replace the independent minimum-night eligibility check. Legacy files without
assumption metadata report that absence rather than claiming zero assumed time.

Use a new versioned aggregate root and retain the derivation manifest. Unchanged
HR/HRV/activity results can be retained from their verified parent because sleep
boundaries and cardiac input windows are unchanged. Existing completed results
and frozen cohort completion markers must not be overwritten or re-signed.
