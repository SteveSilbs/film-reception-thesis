Phase 5E-R v0.1.1 person-link canonicalization hotfix
====================================================

Purpose
-------
Fixes the Phase 5E-R Atlas failure:

    ValueError: Phase 5E-R person links contain duplicate film/person/role rows

The Phase 1A IMDb person-link handoff can legitimately contain repeated rows for the
same film/person/credit_role. Phase 1B already canonicalizes that handoff before
person-level feature construction with:

    drop_duplicates(["film_id", "person_id", "credit_role"], keep="first")

Phase 5E-R now follows the same deterministic project convention. Duplicate source
rows are audited and removed before the entity-film bridge is constructed; they do not
count as additional films or credits. Model V2, Phase 5D, production-company source
capture, support thresholds, ranking definitions, and bootstrap settings are unchanged.

Apply
-----
Extract this hotfix at the repository root, allowing files to overwrite. Then run:

    python -m pytest -q
    python scripts/verify_phase5d_v01_outputs.py
    python scripts/verify_phase5er_production_company_outputs_v01.py
    python scripts/build_phase5er_reception_atlas_v01.py
    python scripts/verify_phase5er_v01_outputs.py

If the Atlas build now passes, continue with Phase 5E:

    python scripts/build_phase5e_definitive_analysis_package_v01.py
    python scripts/verify_phase5e_v01_outputs.py
