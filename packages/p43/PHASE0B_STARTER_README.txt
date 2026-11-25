PHASE 0B STARTER PATCH
======================

Purpose
-------
Begin U.S. Theatrical Feature Scope & External ID Resolution from the locked
16,492-row Phase 0 Parquet. No Rotten Tomatoes target values are redefined.

Install into existing repository
--------------------------------
Extract this ZIP. Copy its contents into the ROOT of your existing
'dmc-film-reception-thesis' folder, preserving subfolders. Choose Replace when
Windows asks about README.md and config/project.yaml.

Then, from PowerShell in the repository root with (.venv) active:

    python -m pytest -q
    python scripts/run_phase0b_preflight.py

Expected test count after this patch in the locked Windows environment: 32 tests
collected; all should pass (the exact pytest summary may vary only if optional
packages are missing).

The preflight makes NO final U.S.-theatrical or feature-film exclusions.
It writes:

    reports/phase0b/phase0b_preflight_summary.json
    reports/phase0b/phase0b_runtime_screening_review.csv
    data/interim/phase0b_external_match_seed.csv.gz

Next external-ID stage
----------------------
Download and hash the official IMDb title.basics snapshot:

    python scripts/download_phase0b_imdb_basics.py

Then generate target-blind IMDb movie candidates:

    python scripts/build_phase0b_imdb_basics_candidates.py

This stage does not auto-accept IMDb matches. It produces candidate evidence for
subsequent disambiguation.
