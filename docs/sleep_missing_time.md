# Sleep summaries with small amounts of missing time

Policy `sleep-bounded-unknown-v3` retains WASO, awakening counts, sleep
efficiency and fragmentation when cumulative missing support within the SPT is
**at most 180 seconds (three minutes), with no percentage cutoff**. The limit
is inclusive and applies to the union of all unknown intervals, rather than to
each gap separately. Missing fraction remains descriptive QC only.
These are explicit study settings, not a claimed validated clinical standard.
The settings are configurable under `[empatica_sleep.missing_time]` or
`[sleepnet_comparison.missing_time]` as `max_seconds = 180.0`. Remove an existing
`max_fraction` entry when migrating a local TOML file. Python entry points accept
`missing_time_options`; `max_fraction=None` explicitly disables the percentage
cap. An explicitly supplied numeric fraction remains supported for deliberate
historical reproductions, but is not part of the current study setting.
Setting `max_seconds=0` restores strict masking whenever any time is unobserved.

All intervals remain half-open UTC instants. Overlapping missing intervals are
unioned and clipped to the SPT. Local diary interpretation and DST handling do
not change. No source samples, classifier labels or sleep boundaries are moved,
filled, averaged or interpolated.

For VH2015, summaries are reconstructed from the assigned native SIB bouts.
Unknown seconds inside those bouts are excluded from TST; unknown seconds
between bouts are excluded from WASO. A gap containing only unknown support
does not create an awakening. Longest-bout and longest-wake-gap estimates use
the observed duration of each identified bout/gap; tolerated missing time is
not turned into a new bout boundary. Sleep efficiency retains its elapsed-SPT
denominator, with observed TST as numerator. This is a partial estimate rather
than an assertion that the missing time was wake. Awake rates retain their
established SPT/TST denominators.

SleepNet uses its scored sleep/wake epochs instead of assigning the space
between sustained boundary bouts to wake. Unscored/unreturned model support is
included in the missing-time union alongside raw recording gaps. Awakening
counts require observed sleep-to-wake transitions. Prediction/classification
is never rerun by a summary refresh.

Every output retains missing seconds/fraction, maximum missing interval,
interval count, observed support, configured limits and policy. Status is
`observed`, `tolerated_unknown_time`, `incomplete_unknown_time`, or `no_spt`.
`sleep_gap_metrics_available` identifies whether gap-sensitive point estimates
are retained. `sleep_missing_fraction_limit_enabled=false` and an empty/null
`sleep_missing_max_fraction` record the absence of a percentage limit. TST/WASO
lower and upper duration bounds include the unresolved
support explicitly. For larger gaps, WASO/awakening/efficiency/fragmentation
remain unavailable; observed TST and duration bounds remain descriptive, as
before. Existing wear rules and minimum-night rules are independent.

Frozen staged runs and SleepNet comparisons include the changed source and
settings in their identities. Use new versioned output roots. Existing completed
results, HR/HRV predictions and signal files are not modified automatically.

## Refresh completed VH2015 summaries

`scripts/refresh_sleep_time_support.py` reconstructs metrics from saved SIB
bouts and the gap audit, copies the saved sleep folders to a new root, verifies
source/output hashes, and records the derivation. It never recalibrates signals
or invokes a classifier, HR model, HRV detector or gait processing. Existing or
overlapping destinations, naive interval timestamps and missing source evidence
are rejected. SPT/guider boundaries and night IDs remain unchanged, so existing
HR/HRV input windows do not change. Rebuild sleep/combined exports from the new
sleep root; this command does not mutate or re-sign frozen cohort run markers.

```bash
python scripts/refresh_sleep_time_support.py \
  --source-root ~/dare-data/analyses/previous/wrist \
  --output-root ~/dare-data/analyses/sleep_bounded_unknown_v3/wrist \
  --summary-only --max-unknown-seconds 180 \
  --participant-ids 900001
```

The saved-summary command currently supports VH2015. SleepNet applies the same
policy in the live shared pipeline using its guider-specific scored epochs;
its prediction caches remain protected by frozen source/configuration checks.

`--summary-only` publishes just the saved sleep tables, assigned bouts,
unknown/nonwear evidence, recording metadata/window and available circadian
metrics needed for sleep aggregation. Large epoch tables and unrelated source
files stay in their immutable parent locations. The manifest identifies this
limited derivative and hashes each retained source and refreshed output. Without
that flag, the command keeps its full-folder-copy behavior. Reuse unchanged
HR/HRV/activity results from the parent when preparing a separate aggregate
refresh: the missing-time rule changes no SPT boundaries or cardiac input windows.
Saved recordings without any SPT may legitimately lack an assigned-bout table;
their existing `no_spt` results remain empty. A missing assigned-bout table for
any recording with saved SPT boundaries is still rejected.
