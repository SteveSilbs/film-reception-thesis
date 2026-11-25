# DMC Thesis — Phase 6S v0.3.1a Human-Validation Deferral Addendum

**Date:** 2026-10-22  
**Classification:** Additive, reversible amendment to *execution timing and permitted claims*, not a rewrite of the frozen study design.  
**Relationship to versioning:** Existing **v0.3.1** is the annotation *codebook and CSV QA* utility. This separate **v0.3.1a** addendum avoids overwriting either that codebook or its validator. 

## 1. Reason for this amendment

The original v0.1/v0.3 study design called for a blinded, human-coded assessment of review sentiment. At the present time, availability/completion of two independent human annotators is unresolved. To prevent an indefinite stall in the supplementary post-outcome analyses, human annotation is temporarily **deferred, not abandoned**. No evidence from human coding is inferred or invented.

## 2. Existing evidence and immutable artifacts

- Original design: `config/phase6s_design_freeze_v01.json`, SHA-256 `a8d1b29d301a22a92916bf7401cf6531e835629dcd0a102b57e0a9a7c308c492`.
- v0.3 validation specification: `config/phase6s_v03_validation_spec.json`, SHA-256 `21861d78ccb8e113a4b44d62944db4ad05963f66d0d03f74978dfbb726e1746d`.
- v0.3 status: `PASS_V03_VALIDATION_AND_BLIND_SAMPLE` and independent verifier `PASS_V03_VERIFY`.
- Scored review excerpts: **949,675**; canonical films with review text: **13,079**.
- Human sample: **400 unique excerpts** in **8 immutable strata**, **50 per stratum**, **80 additionally double-coded assignments**, selection seed **6202601**. The pseudonymized registry remains in `data/processed/phase6s_v03_blind_sample_registry.parquet` and its v0.3 reported SHA-256 remains the controlling registry identity.
- v0.3.1 codebook and validator remain in place; the codebook file may be absent until installed but may not be silently rewritten.
- No changes to Phase 6A, Phase 6A-R, Phase 6S v0.1–v0.3, the canonical master, or frozen V1/V2 prediction models.

## 3. Temporarily authorized research

| Question | Authorized pending human annotation | Strict interpretation |
|---|---|---|
| S1 | Descriptive Fresh/Rotten *verdict concordance*, nonneutral coverage, reference-conditional metrics and paired model contrast | **Not** independent semantic accuracy; reference verdict is not a gold-standard human annotation of excerpt sentiment |
| S2 | TextBlob/VADER agreement and disagreement; comparisons by review length, Top Critic status, genre and film release era | Disagreement is algorithmic sensitivity, **not** a proven error in either model |
| S3 | Film-level association between each algorithm's within-film sentiment-score dispersion and critic–audience outcomes | Report **algorithm-estimated lexical dispersion**, not an independently verified psychological construct |
| S4 | Audience-score association conditional on critic score and prespecified film attributes; both algorithms separately | Observational post-outcome associations; avoid mechanical gap-score overinterpretation and no pre-release prediction |
| S5 | Within-film Top Critic vs other-critic differences in model-based sentiment and TextBlob subjectivity | Algorithmic text-feature contrasts, not proven differences in reviewers' inner views |

**Minimum robustness for subsequent S3–S5 phases:** predeclared analyses for *both* TextBlob and VADER; continuous scores as primary measures; film-level aggregation and film-clustered confidence intervals; sensitivity to review support (primary ≥5), text length, critic category and historical era; matched or covariate-adjusted comparisons as appropriate; Benjamini–Hochberg within prespecified families; transparent divergences between methods; no tuning of sentiment thresholds on outcomes or external gold labels. Respect original discovery 1970–2014 and held-out replication 2015–2023 boundaries when applicable. Do not apply human-validation status retroactively to interim analyses.

## 4. Claims explicitly suspended until further validation

1. "TextBlob or VADER has X% **accuracy identifying intended human sentiment**".
2. "TextBlob/VADER is superior at understanding critics' intended evaluations" on the strength of Rotten Tomatoes verdict agreement alone.
3. "Model-to-model agreement proves validity".
4. "Humans agree at a certain reliability" before two-coder coding, reliability and adjudication.
5. "Sentiment caused critics or audiences to react differently," or "post-release reviews improve pre-release prediction".

Rows labeled Fresh/Rotten and `scoreSentiment` are the same binary editorial reference encoding. A large reference agreement or high sample size cannot replace domain-specific independent human validation.

## 5. Reversal and reinstatement: **no retroactive overwriting**

The `manage_phase6s_annotation_deferral_v031a.py` utility records decisions in append-only, sequential event JSON files. Its derived `status.json` may change, but all earlier event files are retained. The tool checks frozen prerequisite hashes and the unchanged sample registry before any transition.

- `--action defer` records **ANNOTATION_DEFERRED_COMPUTATIONAL_ONLY**; permits computational S1–S5 *under the restrictions above*.
- `--action resume` records **ANNOTATION_RESUMED_HUMAN_VALIDATION_PENDING** and allows the same frozen 400/80 sample to be coded at any subsequent time.
- Run the original v0.3.1 annotation validator in final mode. Then `--action register-qa` can register either **SINGLE_CODER_QA_COMPLETE_UNVALIDATED** or **DUAL_CODER_QA_COMPLETE_RELIABILITY_PENDING**, based on a passing existing QA report. The latter means *both sheets are complete*, not that reliability or semantic accuracy has been established.
- If only one coder initially finishes, resume again if a second coder becomes available, and register final two-coder QA subsequently.
- A later independently versioned phase must quantify coder agreement on the 80 overlaps, decide adjudication without viewing model scores, and perform design-weighted human-reference analyses. It should **supplement** rather than rewrite all previous computational estimates.
- Reconcile interim research conclusions with new validation evidence **prospectively**. Clearly label earlier results as pre-human-validation analyses; if new evidence contradicts an inference, report the discrepancy openly rather than silently altering earlier reports or reusing their old hashes.

**Important:** `--action resume` does not complete annotation. Even `--action register-qa` does not itself establish human-ground-truth accuracy or inter-annotator reliability.

## 6. Privacy and audit scope

No raw excerpts, original review IDs, annotation IDs, individual human labels or coder notes enter amendment outputs. Only frozen sample counts, source hashes, coarse QA statuses and transition timestamps are recorded. Preserve `data/private/` as untracked and restrict access; the utility does not open that directory. The append-only ledger is tamper-*evident* across events but is not a cryptographically notarized record; commit the amendment documentation and event files to private version control if a durable external audit trail is required, excluding all annotation sheets and review text.

## 7. Next research phase

Following successful local execution of this addendum, a separately versioned **Phase 6S v0.4** may undertake S3–S5 film-level statistical work. v0.4 must not silently promote verdict concordance into semantic model accuracy. If annotation becomes available mid-analysis, the same v0.4 numerical outputs can remain frozen while human evidence is added and interpretations are revised in separately identified supplements.
