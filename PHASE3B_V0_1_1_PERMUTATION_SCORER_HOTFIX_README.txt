Phase 3B v0.1.1 — permutation-importance scorer hotfix

Problem fixed
-------------
Phase 3B v0.1 used sklearn.metrics.make_scorer(f1_score, average="macro", ...)
for permutation importance on the string-valued three-class primary target. On
some scikit-learn versions this scorer path propagated the binary default
pos_label=1 into response validation, causing:

  ValueError: pos_label=1 is not a valid label: It should be one of
  ['audience_higher' 'critic_higher' 'similar_reception']

Fix
---
Permutation importance now receives explicit estimator-level scoring callables
for each frozen task metric:

* primary_gap_direction_t10       -> macro F1 over the three frozen string labels
* secondary_polarization_binary   -> balanced accuracy
* secondary_score_gap_regression  -> negative MAE (so larger scorer is better)

This bypasses binary pos_label handling and exactly matches the metrics frozen
in Phase 1C / used through Phases 2A–2C.

Scope
-----
This hotfix does NOT alter Phase 2C or Phase 3A outputs, model specifications,
predictions, targets, thresholds, hyperparameters, or the Phase 3B analysis
plan. No earlier phase needs to be rebuilt.

Regression protection
---------------------
New tests execute sklearn.inspection.permutation_importance directly with the
three-class string target and verify the binary/regression scoring directions.

Install
-------
Copy this patch over the repository and replace existing files. Then run:

  python -m pytest -q
  python scripts/verify_phase3a_v01_outputs.py
  python scripts/build_phase3b_interpretive_sensitivity_v01.py
  python scripts/verify_phase3b_v01_outputs.py

Phase 3B output filenames remain v01 because the original v0.1 build did not
complete successfully and therefore produced no valid competing output set.
