# Phase 5K v0.2 — Repeated-Control Dependence Sensitivity

## Purpose

The frozen Phase 5K v0.2 matched analysis contains 112 eligible
control-event rows representing 93 unique control performers.
Fourteen control performers appear in more than one matched Oscar
event, producing 19 repeated control-event appearances beyond the
number of unique control people.

Because repeated performers induce dependence across otherwise
event-level matched contrasts, a diagnostic sensitivity analysis was
performed before the Phase 5K v0.2 results were frozen.

## Frozen design

No Phase 5K v0.1.3 identity, event, support, contamination, matching,
or reception-outcome rule was changed.

Primary matched sample:

- 62 matched winner events
- 112 matched control-event rows
- 93 unique control performers
- 14 recurring control performers
- 19 duplicate control-event appearances beyond unique performers

## Sensitivity 1 — leave-one-repeated-control-person-out

Each recurring control performer was removed in turn and the primary
matched contrasts were recomputed.

Maximum absolute shifts in the mean matched contrast were:

- critic score: < 1.0 point
- audience score: < 1.0 point
- signed critic-audience gap: < 0.5 point
- absolute critic-audience gap: < 0.5 point

Removing any single recurring performer eliminated at most two matched
events because no eligible control remained for those event sets.

No recurring control performer materially drove the aggregate results.

## Sensitivity 2 — person-linked multiplier bootstrap

A deterministic multiplier/bootstrap sensitivity assigned the same
resampling weight to a recurring control performer wherever that
performer appeared while independently weighting winner events.

Dependence-aware mean intervals for the median-control specification
were:

- critic score: -6.50 to +9.55
- audience score: -5.89 to +6.48
- signed score gap: -5.35 to +5.75
- absolute score gap: -3.04 to +3.32

All intervals continued to span zero and were only modestly wider than
the primary event-bootstrap intervals.

## Interpretation

Repeated control-person dependence is present but does not materially
alter the principal Phase 5K v0.2 conclusion.

The overall matched analysis provides no evidence of a distinct
post-award reception shift among first-time acting Oscar winners
relative to eligible non-winning nominees from the same award year
and acting category.

These analyses remain descriptive and non-causal. No formal
null-hypothesis tests or estimator/model fits were performed.

Category-specific results remain exploratory because this dependence
sensitivity was designed for the overall matched analysis rather than
every category-specific subgroup.
