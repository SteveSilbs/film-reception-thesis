PHASE 4A v0.1 — DEFINITIVE ANALYSIS PACKAGE & REPORTING FREEZE

Purpose
-------
Create the definitive technical reporting package from already-verified Phase 3A/3B/3C artifacts. This phase performs no estimator fitting and no new parameter selection.

Before running
--------------
python scripts/verify_phase3b_v01_outputs.py
python scripts/verify_phase3c_v01_outputs.py
python -m pytest -q

Build
-----
python scripts/build_phase4a_definitive_analysis_package_v01.py

Verify
------
python scripts/verify_phase4a_v01_outputs.py

Outputs
-------
reports/phase4a/
  tables/table01_population_temporal_design.csv
  tables/table02_locked_final_performance.csv
  tables/table03_primary_class_performance.csv
  tables/table04_key_temporal_drift.csv
  tables/table05_target_definition_robustness.csv
  tables/table06_review_support_reliability.csv
  tables/table07_stable_predictive_characteristics.csv
  tables/table08_probability_decision_closeout.csv
  phase4a_v01_results_registry.csv
  phase4a_v01_results_registry.json
  phase4a_v01_methods_analysis_audit.csv
  phase4a_v01_limitations_registry.csv
  phase4a_v01_research_question_evidence_matrix.csv
  phase4a_v01_final_figure_selection.csv
  phase4a_v01_statistical_results_interpretation_guide.md
  phase4a_v01_design_compliance.json
  phase4a_v01_summary.json
  phase4a_v01_output_hashes.json
  figures/main_text/*
  figures/appendix/*

Scientific guardrails
---------------------
- Phase 2C remains the authoritative primary result.
- Phase 3A/3B/3C analyses remain post-primary.
- No model, feature, hyperparameter, calibration, or threshold search occurs.
- No new final-test parameter selection occurs.
- The interpretation guide is an analytical scaffold, not submission-ready thesis prose.
