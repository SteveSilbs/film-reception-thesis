PHASE 3A v0.1 — FINAL RESULTS CONSOLIDATION, ERROR ANALYSIS & INTERPRETIVE DIAGNOSTICS

Apply this patch over the repository only after Phase 2C v0.1 has been successfully built, hash-verified, committed, and pushed.

This release does not fit models. It verifies the complete Phase 1A–2C artifact chain and analyzes only frozen validation/final-test predictions plus preexisting metadata.

Run:
  python -m pytest -q
  python scripts/build_phase3a_interpretive_diagnostics_v01.py
  python scripts/verify_phase3a_v01_outputs.py

Phase 3A includes deterministic bootstrap uncertainty, confusion/error tables, confidence/probability diagnostics, regression residuals, validation-to-test outcome/covariate shift, and post-primary subgroup/genre slices.

The Phase 2C primary metrics remain authoritative. Subgroup/drift diagnostics cannot alter the primary specification or justify a second primary test.
