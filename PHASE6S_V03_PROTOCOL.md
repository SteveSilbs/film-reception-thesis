# Phase 6S v0.3 — Validation Contract and Interpretation Boundaries

## Inputs are fixed and independently pinned

- Review-level v0.2 numeric Parquet SHA-256: `87db6650f05f34d8e6195c4048d82f7cccc78f85e547d6721c1eeef581ae344e`.
- Film-level v0.2 numeric Parquet SHA-256: `3ebbcfbae1179e16fd181e7535fef604bff9d660d5331201b1616221e9db9cf8`.
- v0.2 reported status: `PASS_V02_DUAL_SCORING`; review N: 949,675; film N: 13,180; films with text: 13,079.
- Original Phase 6S v0.1 config SHA-256: `a8d1b29d301a22a92916bf7401cf6531e835629dcd0a102b57e0a9a7c308c492`.
- No pre-release predictive modeling, parameter optimization, lexical-score calibration or revised sentiment thresholds.

## Reference label is a verdict, not semantic truth

RT Fresh/Rotten and `scoreSentiment` are redundant encodings. The same 949,675 reviews are evaluated with TextBlob and VADER using three-way lexical categories: positive, neutral, negative. The archival reference is binary. The primary summary must distinguish:

1. **Strict concordance:** matching positive/negative labels ÷ all reviewed excerpts (neutral is a nonmatch).
2. **Coverage:** fraction of all excerpts scored positive or negative by that model.
3. **Selective concordance:** matching positive/negative labels ÷ only the model's nonneutral predictions. The denominator differs by model.
4. **Selective balanced concordance:** mean of positive-verdict and negative-verdict recalls, conditional on nonneutral predictions.
5. **Paired same-review nonneutral comparison:** count review cases where both methods issue nonneutral predictions and show which method agrees with the archival verdict. No unclustered p-value.

Model-vs-model three-class agreement is also reported. Stratify descriptive diagnostics by `is_top_critic`, excerpt length (`<10`, `10–24`, `25–49`, `≥50` words), film release era (`1970–1989`, `1990–2004`, `2005–2014`, `2015–2023`) using the **canonical film U.S. theatrical release year**, and RT verdict. Do not substitute `creationDate` for the film release year.

## Human sample (historical design frozen in v0.1)

Population: 949,675 scored canonical review excerpts. Original frozen v0.1 sampling strata: verdict × Top Critic status × `<10` / `≥10` words (2×2×2=8). Seed 6202601. Select 50 distinct review excerpts from each stratum, total **400**. Independently select 10 from each of the eight already-sampled strata, total **80** second-coder assignments. Selections are stable SHA256 hash ranks using the seed; thus they do not depend on input iteration order, model labels or review text content. Maintain stratum population sizes and inverse-probability sampling weights in the local pseudonymized registry.

The human coder must be blind to the RT verdict and both lexical sentiment outputs. Primary stance categories are `positive`, `negative`, and `neutral_mixed` (the frozen `neutral/mixed` category); use an independent uninterpretable flag if the excerpt lacks enough information. Do not revise primary categories in response to model discrepancies. Since only 80 excerpts are double coded, first quantify agreement/reliability and resolve a separate adjudication policy before comparing model scores with human stance. The sample is stratified rather than self-weighting.

## Integrity and dissemination

The main v0.3 pipeline reads **numeric-only pseudonymous review Parquet**, with source/metadata checks, and exports aggregate results plus a local sample registry. It does not touch raw review text. A separate explicit opt-in operation constructs local-only blinded excerpt sheets; never include those sheets, direct review identifiers, or quotations in reports. The code will not overwrite any v0.3 outputs. Phase 6A, 6A-R, v0.1 and v0.2 remain immutable.

## Acceptance gates

- All expected input hashes, existing PASS status and canonical identities checked.
- Exact reproduction of v0.2 cross-tab and class-count totals.
- Full subgroup partition totals reconcile to 949,675.
- Eight frozen sample strata, **400** unique excerpts, **80** designated double-coded and 10 per stratum.
- Output files hash-verified by an independent v0.3 verifier.
- No raw review text or critic-identifying fields in principal reports/registry.
- Human validation conclusions held until annotations are independently completed.
