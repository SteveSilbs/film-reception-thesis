
PHASE 5M v0.4.1 PATCH README
============================

Trigger
-------
The first Phase 5M v0.4 run failed in the predeclared local same-age-band model:

    two_way_demean failed after 1,000 iterations
    last max change = 3.585e-08
    required tolerance = 1e-10

The solver was converging but had reached the iteration cap.

Correction
----------
Increase only the alternating-projection iteration ceiling:

    1,000 -> 10,000 iterations

The numerical tolerance remains 1e-10.

Scientific design unchanged
---------------------------
No change was made to:
- role/outcome families;
- eligibility;
- novice/established/veteran thresholds;
- reconstructed career-stage definitions;
- chronological-age bands;
- late-starter definition;
- fixed effects;
- cluster-robust covariance;
- multiplicity correction;
- estimands or focal terms.

Provenance
----------
The earlier v0.4 attempt aborted before producing a valid output package.
All repaired outputs are written with phase5m_v041_* names.

This is explicitly a post-outcome-reopening COMPUTATIONAL hotfix. It was
motivated solely by the reported numerical convergence diagnostic, not by any
coefficient, p-value, effect direction, or substantive result.
