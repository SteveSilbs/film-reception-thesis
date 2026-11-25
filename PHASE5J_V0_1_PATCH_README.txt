Phase 5J v0.1 — Tier 5 Actor-to-Director Role-Transition Case Studies

Apply this patch at the repository root over the Phase 5I v0.1 codebase.

Run:
  python -m pytest -q
  python scripts/build_phase5j_actor_to_director_transition_case_studies_v01.py
  python scripts/verify_phase5j_v01_outputs.py

Phase 5J is descriptive post-model analysis. It uses exact frozen IMDb identities and mutually exclusive actor_only / director_only / actor_and_director film groups. It does not interpret film reception as acting or directing quality and does not reopen model development.
