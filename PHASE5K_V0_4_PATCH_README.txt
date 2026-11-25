Phase 5K v0.4 — Outcome-Blind Pre-Event Covariate-Balance Audit

Prerequisite:
- Phase 5K v0.3.2 literature/methods integration frozen and tagged as phase5k-v0.3.2.

Purpose:
- diagnose pre-event observed balance in the already-frozen 62-event matched roster;
- preserve exactly 62 winner events and 112 control-event rows;
- give each event equal total control weight;
- report standardized mean differences and a Love plot;
- use target-free Phase 1A career-history metadata and frozen Academy identities only.

Predeclared covariates:
1. frozen PRE-window acting-film count
2. canonical prior acting-film count
3. canonical prior active-year count
4. canonical career tenure
5. prior acting-Oscar nominations within the 1974+ Phase 5K identity horizon

No Phase 1C outcome file is opened.
No critic/audience/gap outcome is read.
No matched set is changed.
No propensity model is fit.
No formal null test or p-value is computed.
No causal claim is authorized.

Run:
  pytest -q tests\test_phase5k_v04.py
  python scripts\build_phase5k_pre_event_balance_v04.py
  python scripts\verify_phase5k_v04_outputs.py
