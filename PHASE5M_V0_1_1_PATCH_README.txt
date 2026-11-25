
PHASE 5M v0.1.1 PATCH README
============================

Trigger
-------
Initial Phase 5M v0.1 failed closed because 80 person-role rows had a raw IMDb
reconstructed debut year later than the first frozen DMC role-film year.
Examples shown by the run were one-year differences.

Correction
----------
The source reconciliation policy now:
1. preserves raw imdb_role_debut_year;
2. computes raw_imdb_minus_dmc_first_year;
3. automatically reconciles only positive gaps <= 1 year;
4. defines effective_role_debut_year as the DMC first year for those audited
   one-year conflicts;
5. fails closed on any positive gap > 1 year;
6. writes every positive conflict to an explicit audit CSV.

No critic/audience outcomes are read and no reception comparison is performed.

This is a source-consistency hotfix, not an analytical-results adjustment.
