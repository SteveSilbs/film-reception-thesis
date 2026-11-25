PHASE 5K v0.1 — OSCAR ACTING-WINNER EVENT-STUDY ENRICHMENT / DESIGN FREEZE

Purpose
-------
Add an official-Academy-source enrichment and outcome-blind event-study design freeze before any Oscar pre/post reception analysis.

New workflow
------------
1. Fetch and hash official Academy Awards Database result pages locally:
   python scripts/fetch_phase5k_academy_acting_records_v01.py

2. Build the Academy acting registry, outcome-blind IMDb crosswalk, first-win event registry,
   event-film exclusions, support-count audit, and same-year/category control registry:
   python scripts/build_phase5k_oscar_event_design_freeze_v01.py

3. Verify source hashes, event windows, support/control rules, output hashes, and no-outcome exposure:
   python scripts/verify_phase5k_v01_outputs.py

Manual identity review
----------------------
Unresolved/ambiguous Academy records are written to:
  reports/phase5k/phase5k_v01_identity_manual_review_queue.csv

Documented overrides belong in:
  config/phase5k_identity_overrides_v01.csv

Phase 5K v0.2 must NOT run until focal winner/control identities are resolved and the v0.1
summary reports design_freeze_ready_for_v02=true.

Scientific boundary
-------------------
- RT critic scores read: NO
- RT audience scores read: NO
- RT score gaps read: NO
- reception comparisons: 0
- estimator fits: 0
- V1/V2 changes: NO
- Phase 5 predictive development reopened: NO
- causal Oscar-effect claims: prohibited
