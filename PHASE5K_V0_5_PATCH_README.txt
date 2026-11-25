Phase 5K v0.5 — Outcome-Blind Bounded Calibration-Weight Freeze

Prerequisite:
- Phase 5K v0.4 frozen and tagged as phase5k-v0.4.

A pre-freeze unconstrained exact-tilting prototype was rejected outcome-blind
because it failed convergence and collapsed nearly all multi-control events
onto one nominee. No reception outcomes were read.

Final v0.5 design:
- preserve all 62 winner events and 112 control-event rows;
- event total control weight = 1;
- singleton events remain weight 1;
- multi-control nominee weight >= 20% of its equal-event base weight;
- multi-control nominee weight <= 0.80;
- minimize relative entropy from equal-event weights;
- require each frozen-scale covariate discrepancy <= 0.10 SMD units;
- require actual post-weight |SMD| <= 0.10;
- calibrated control ESS >= 60% of base ESS.

No Phase 1C outcome file is opened.
No reception comparison is calculated.
No matched unit is added or removed.
No formal null test or p-value is computed.
No causal claim is authorized.

Run:
  pytest -q tests\test_phase5k_v05.py
  python scripts\build_phase5k_calibration_weight_freeze_v05.py
  python scripts\verify_phase5k_v05_outputs.py
