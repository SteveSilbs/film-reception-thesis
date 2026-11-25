PHASE 5E / 5E-R v0.1 PATCH
============================

This patch adds:

1. Phase 5E-R TMDb production-company post-freeze source enrichment.
2. Phase 5E-R Reception & Divisiveness Atlas for actors, genres, writers,
   directors, and production companies.
3. Phase 5E definitive Model V2 analysis/reporting package.

IMPORTANT RUN ORDER
-------------------

After Phase 5D is committed and verified:

  python scripts/verify_environment.py
  python -m pytest -q
  python scripts/verify_phase5d_v01_outputs.py

Then capture production-company data. This can require many TMDb API calls the
first time. The repository .env should contain TMDB_API_READ_TOKEN, as in prior
TMDb phases. The token is never written to an output artifact.

  python scripts/build_phase5er_production_company_enrichment_v01.py
  python scripts/verify_phase5er_production_company_outputs_v01.py

Then build the Atlas:

  python scripts/build_phase5er_reception_atlas_v01.py
  python scripts/verify_phase5er_v01_outputs.py

Then build the final synthesis package:

  python scripts/build_phase5e_definitive_analysis_package_v01.py
  python scripts/verify_phase5e_v01_outputs.py

The production-company raw cache is resumable. If an API run is interrupted,
rerun the same command. Do not use --refresh unless you intentionally want a
new external-source snapshot.

The Atlas is target-derived and post-freeze. It must never be used to reopen
Model V2 selection. Distributor is never substituted for production company.

Phase 5E performs zero estimator fits and closes retrospective Model V2
analysis. A new independent performance claim requires genuinely new
prospective data.
