# Phase 5K v0.2 — Frozen Oscar Acting Event-Study Reception Analysis

## Purpose
Phase 5K v0.2 executes the reception analysis authorized by the immutable Phase 5K v0.1.3 design freeze. It is post-outcome descriptive analysis. It does not reopen Academy identity resolution, event definitions, support thresholds, event-film exclusions, washout timing, or control-contamination rules.

## Frozen input design
The source design is commit/tag `phase5k-v0.1.3` / `oscar_acting_event_study_enrichment_design_freeze_v0.1.3`.

Primary event: first competitive acting Oscar win, award years 1974–2016.

For award year Y:
- PRE: Y-4 through Y, excluding the nominated event film;
- WASHOUT: Y+1, excluded;
- POST: Y+2 through Y+6.

Support threshold: at least 3 frozen principal acting-credit films in PRE and 3 in POST.

Controls: same-award-year, same-acting-category nonwinning nominees, excluding prior acting winners and nominees who win through the focal post horizon.

The frozen design yields 76 support-eligible winner events and 174 eligible control-event rows. Sixty-two of the 76 eligible winner events have at least one eligible matched control, comprising 112 control-event rows in the primary matched comparison. Fourteen eligible winners therefore contribute to winner-only PRE/POST analysis but not the matched comparison.

## Outcomes
Phase 1C frozen film-level reception outcomes are loaded only after the v0.1.3 freeze:
- critic score;
- audience score;
- signed score gap = audience minus critic;
- absolute score gap = absolute audience-minus-critic disagreement.

The Phase 1C snapshot semantics remain in force: these are point-in-time Rotten Tomatoes reception measures from the frozen source snapshot, not opening-week/release-week reception.

## Primary winner analysis
For each eligible winner and outcome, calculate the median across qualifying PRE films and the median across qualifying POST films. The winner change is:

`POST person-period median - PRE person-period median`.

Cross-winner tables report the mean and median of those 76 person-level changes, quartiles/range, and deterministic percentile-bootstrap descriptive intervals.

## Primary matched nominee comparison
The matched analysis is restricted to the 62 support-eligible winner events having at least one frozen eligible control.

For each event and outcome:
1. calculate each person's POST-minus-PRE median change;
2. calculate the median change across eligible controls in that same award year/category;
3. calculate `winner change - control-set median change`.

This yields one primary matched contrast per focal Oscar event and outcome, so events with more controls do not receive greater cross-event weight. A secondary sensitivity replaces the control-set median with the control-set mean.

The matched contrast is descriptive and DiD-like in form, but it is **not** a causal difference-in-differences estimator.

## Category diagnostics
Winner-only changes and matched event-level contrasts are also summarized separately for:
- actor leading;
- actor supporting;
- actress leading;
- actress supporting.

These are descriptive heterogeneity diagnostics, not model-selection or multiple-testing exercises.

## Uncertainty and testing policy
The phase reports deterministic percentile-bootstrap intervals across person-level winner changes or event-level matched contrasts. No formal null-hypothesis tests or p-values are performed. No estimator/model fitting occurs.

## Interpretation boundary
A positive critic/audience delta means higher median post-window reception. A positive signed-gap delta means post-window reception shifts toward audiences relative to critics. A positive absolute-gap delta means greater critic-audience disagreement.

A positive matched contrast means the winner's PRE-to-POST change exceeds the same-year/category eligible-control-set change on that outcome.

None of these quantities identify the causal effect of winning an Oscar. Film-level reception also cannot be interpreted as the individual's acting-performance quality.
