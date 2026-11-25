# Phase 6B v0.2.1 — Blinded Structured Close-Reading Packet Hotfix

## Purpose

Phase 6B v0.2.1 retains the v0.2 design and is the first stage permitted to read critic-review prose after the Phase 6B v0.1 matched-sample and review-ID design freeze. Its purpose is narrowly procedural: materialize the already-frozen 120 critic reviews into a private blinded coding packet without exposing reception outcomes, film identity, critic identity, publication identity, or pair membership to the coding instrument.

It does **not** perform the qualitative interpretation itself and does not unblind the researcher to the reception relationship. It changes no Model V1 or Model V2 result and performs zero estimator-model fits.

## Frozen inputs

The stage consumes only Phase 6B v0.1 artifacts whose hashes are verified before text exposure:

- 10 matched critic-higher/audience-higher pairs;
- 20 films;
- 120 unique frozen review IDs;
- 24-review reliability-recode subset;
- the 12-code qualitative codebook;
- the 10-question hypothesis registry;
- the Phase 6B v0.1 compliance record documenting that no quotation had been examined during design freeze.

The film sample, review IDs, codebook, hypotheses, and quote universe remain immutable. v0.2.1 does not substitute a new review when a frozen ID has no codable text.

## Review-text exposure boundary

The raw Rotten Tomatoes critic-review archive is cryptographically verified. The builder requests only `reviewId` and `reviewText`, and only rows corresponding to the 120 previously frozen review IDs are retained for text exposure.

If a frozen review ID appears more than once with identical prose, the duplicate source rows are canonicalized. If repeated rows contain conflicting nonempty prose, execution stops because the source text is ambiguous.

If a frozen review ID has no source row, has only empty source prose, or becomes empty after the already-frozen mechanical cleanup, v0.2.1 **does not choose a replacement review**. The frozen ID remains part of the 120-review design universe but is recorded as unavailable for coding. The primary coding packet therefore contains the number of codable frozen units rather than forcing exactly 120 text rows. A version-controlled audit table records each unavailable frozen review ID and a mechanical reason. The verifier requires `codable + unavailable = 120` and requires zero post-freeze substitutions.

Review prose receives only the same outcome-blind mechanical cleanup validated in Phase 6A-R, including HTML/entity and known archive-boilerplate normalization. No reception-dependent text deletion or term filtering is permitted.

## Private coding packet

The primary coding packet contains one row for each codable frozen review with newly randomized deterministic identifiers of the form `P6B_U_###`. It contains:

- `coding_unit_id`;
- cleaned `review_text_for_coding`;
- C01–C11 coding fields;
- C12 emergent-code fields;
- coder-confidence, analytic-memo, and coding-status fields.

It does **not** contain:

- pair ID;
- film ID or title;
- frozen review ID;
- critic score, audience score, score gap, or reception group;
- critic name;
- publication;
- Top Critic status.

Coding-unit order is assigned by a frozen SHA-256-based ordering rather than film/pair order.

## Sealed keys

A private blind key maps the codable coding-unit IDs back to frozen review and pairing metadata. A second sealed key connects the 24 reliability-recode units to their original coding units.

Both keys are written only under `data/interim/phase6b_v02/`, which is Git-ignored. They are explicitly labeled `SEALED` and must remain unopened until primary coding and the reliability recode are locked.

## Reliability recode

The codable members of the 24 reviews frozen in Phase 6B v0.1 are emitted as a second independent packet with IDs `P6B_R_###`. Their order is independently randomized. The reliability packet must not be started until the complete availability-adjusted primary coding packet has been completed and frozen.

The purpose is to estimate coding stability without allowing the researcher to deliberately reproduce the first-pass code.

## Data handling and copyright boundary

Full critic-review prose is persisted only inside private Git-ignored interim files. Version-controlled `reports/phase6b/` artifacts contain row counts, hashes, protocol, exposure audit, compliance, and the private-packet manifest, but no review prose.

Future thesis quotations remain limited to the frozen review IDs that actually contain codable source text; unavailable frozen IDs are not replaced from outside the v0.1 quote universe. Quotations are not selected during v0.2 packet creation or during coding.

## Required sequence after v0.2

1. Build and verify the v0.2 packet.
2. Do not open either sealed key.
3. Complete all codable primary coding rows; do not replace any frozen review listed as unavailable.
4. Freeze/hash the completed primary coding packet.
5. Complete the 24-review reliability recode without consulting the first-pass codes.
6. Freeze/hash the recode packet.
7. Only then unblind reception groups and pair membership for analysis.
8. Any quotation selection must remain within the frozen 120-review universe.

## Claim limits

Phase 6B remains post-outcome qualitative analysis. It may contextualize the robust conditioned discourse patterns identified in Phase 6A-R. It cannot establish causality and cannot be used as evidence of pre-release predictive capability.
