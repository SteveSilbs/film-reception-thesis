Phase 5J v0.1.1 JSON boolean serialization hotfix

Purpose
-------
Fix a Windows/local runtime failure in the Phase 5J v0.1 builder where a Pandas/NumPy boolean scalar produced by an .all().all() expression was passed to the deterministic JSON writer. The standard JSON encoder rejects that NumPy scalar even though it prints as bool.

Change
------
In scripts/build_phase5j_actor_to_director_transition_case_studies_v01.py, explicitly cast unsupported_pure_role_contrasts_suppressed to a native Python bool before writing phase5j_v01_design_compliance.json.

Scientific impact
-----------------
None. This hotfix does not change the frozen case roster, role assignments, support thresholds, transition definitions, tables, figures, estimators, models, or interpretation rules. It only allows the already-defined design-compliance payload to serialize and permits the builder to continue to the output-hash manifest.

Apply
-----
Extract this hotfix at the repository root with overwrite enabled, then rerun the Phase 5J builder and verifier.
