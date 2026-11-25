# Phase 6B v0.2.2 — Pre-Coding Availability Closeout

## Purpose

Phase 6B v0.2.2 freezes how unequal review-text availability will affect the later qualitative synthesis **before any blinded codes are entered**. Phase 6B v0.1 froze 120 review IDs without inspecting review prose. Phase 6B v0.2.1 then materialized only codable text from those frozen IDs and transparently retained unavailable IDs without substitution. The real handoff contains 105 codable and 15 unavailable frozen reviews, with 20 of 24 reliability-recode units codable.

This closeout reads no review prose and opens no sealed key. It uses only frozen review metadata and the v0.2.1 availability audit.

## Frozen pair-coverage rule

Each matched pair originally contains two blind films with six frozen review IDs per film.

A pair is eligible for the **primary matched-pair qualitative synthesis** only when **both film sides retain at least four codable frozen reviews**.

- `primary_full`: both sides retain all six reviews.
- `primary_partial`: both sides retain at least four reviews, but at least one side retains fewer than six.
- `contextual_only_insufficient_balanced_text_coverage`: either side retains fewer than four codable reviews.

A contextual-only pair is **not replaced**. Its codable reviews remain in the 105-row blinded coding packet and are still coded under the frozen codebook, but that pair cannot carry an equal-weight confirmatory pair-level claim.

This rule is defined from availability counts only. No review wording, code, outcome-unblinding, or quote quality is used.

## Reliability rule

The reliability subset remains the original frozen 24-review subset. The analysis will use all codable frozen recode units. No replacement review is selected, and balanced recode coverage within every pair is not required. Reliability is therefore an overall coding-consistency sensitivity rather than a pair-by-pair reliability estimate.

## Real-data expected hierarchy

Under the frozen rule, the observed availability pattern should yield:

- 10 frozen matched pairs preserved;
- 9 primary matched pairs (18 films);
- 1 contextual-only matched pair (2 films);
- 105 codable reviews retained for blinded coding;
- 15 unavailable frozen reviews;
- 20 codable reliability-recode units out of 24;
- 0 post-freeze review substitutions.

The contextual pair is determined by the rule, not hard-coded by identity.

## Guardrails

Phase 6B v0.2.2:

- does not read or inspect review prose;
- does not open or parse either sealed key;
- does not modify the 120 frozen review IDs;
- does not modify the 10-pair sample;
- does not substitute unavailable reviews;
- does not remove contextual-pair reviews from blinded coding;
- does not alter the codebook or hypotheses;
- performs zero estimator fits;
- does not modify Model V1 or Model V2;
- does not reopen Phase 5 model development;
- makes no causal or pre-release prediction claim.

## Next stage

After v0.2.2 is verified, complete the existing 105-row blinded primary coding packet under the frozen nine-primary/one-contextual hierarchy. Freeze the primary coding file, then complete the 20 codable reliability-recode units, freeze that recode, and only then permit unblinding and pair-level synthesis.
