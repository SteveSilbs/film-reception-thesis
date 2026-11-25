Phase 5K v0.2 — Frozen Oscar Acting Event-Study Reception Analysis

Prerequisite:
- Phase 5K v0.1.3 design freeze complete and tagged.
- reports/phase5k/phase5k_v01_summary.json reports design_freeze_ready_for_v02=true.
- Frozen Phase 1A and Phase 1C inputs remain unchanged and hash-verifiable.

This patch adds a new v0.2 analysis layer. It does not modify src/dmc_thesis/phase5k.py or any v0.1.3 report/config semantics.

Primary frozen sample:
- 76 support-eligible first-win winner events.
- 174 eligible control-event rows in the v0.1.3 registry.
- 62 support-eligible winner events have >=1 eligible matched control.
- 112 control-event rows enter the primary matched comparison.
- 14 support-eligible winners are winner-only because no eligible matched control exists.
- 62 otherwise eligible control-event rows are not used because their focal winner is support-ineligible.

Primary outcomes:
- critic_score
- audience_score
- score_gap = audience - critic
- absolute_score_gap

Primary person-period statistic: median across qualifying films.
Matched primary contrast: winner PRE-to-POST median change minus the median PRE-to-POST change among eligible same-year/category controls.
Secondary matched sensitivity: control-set mean change.

No causal Oscar-effect claim, model fitting, model selection, p-values, V1/V2 modification, Phase 5 model reopening, or Phase 6 modification is permitted.

Run after applying:
  pytest -q tests/test_phase5k.py tests/test_phase5k_v02.py
  python scripts/build_phase5k_oscar_event_study_v02.py
  python scripts/verify_phase5k_v02_outputs.py
