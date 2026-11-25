Phase 5K v0.3 — Reporting Closeout / Thesis-Integration Bridge

Adds:
- src/dmc_thesis/phase5k_v03.py
- scripts/build_phase5k_reporting_closeout_v03.py
- scripts/verify_phase5k_v03_outputs.py
- tests/test_phase5k_v03.py
- docs/phase5k_reporting_closeout_v0_3.md

Requires:
- frozen tag phase5k-v0.2
- completed Phase 5K v0.1.3 and v0.2 report outputs
- completed repeated-control dependence sensitivity outputs

Does NOT:
- modify Phase 5K v0.1.3 or v0.2 results
- modify Phase 4A
- read Phase 1C outcomes directly
- fit models
- run formal null-hypothesis tests
- make causal Oscar-effect claims

Run:
  pytest -q tests\test_phase5k.py tests\test_phase5k_v02.py tests\test_phase5k_v03.py
  python scripts\build_phase5k_reporting_closeout_v03.py
  python scripts\verify_phase5k_v03_outputs.py
