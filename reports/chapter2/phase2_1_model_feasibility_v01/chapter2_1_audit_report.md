# DMC Film Reception Thesis — Chapter 2.1 Feasibility Audit v0.1

**This is a structural/eligibility audit only. No models were fitted and no model has been declared statistically superior.**

Master: `data\processed\dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet`
Film records: **13,180**
Columns: **266**
Features specified: **63**
Features present: **63**
Feasible screening candidates: **63**

## Outcome coverage

| Outcome | Available valid films | Coverage |
|---|---:|---:|
| critic_score | 13,180 | 100.00% |
| audience_score | 13,180 | 100.00% |
| signed_gap_audience_minus_critic | 13,180 | 100.00% |
| absolute_gap | 13,180 | 100.00% |

## Feasibility status by model and target

| Model | Outcome | Status |
|---|---|---|
| M01 | critic_score | PRELIMINARY_READY |
| M01 | audience_score | PRELIMINARY_READY |
| M01 | signed_gap_audience_minus_critic | PRELIMINARY_READY |
| M01 | absolute_gap | PRELIMINARY_READY |
| M02 | critic_score | PRELIMINARY_READY |
| M02 | audience_score | PRELIMINARY_READY |
| M02 | signed_gap_audience_minus_critic | PRELIMINARY_READY |
| M02 | absolute_gap | PRELIMINARY_READY |
| M03 | critic_score | PRELIMINARY_READY |
| M03 | audience_score | PRELIMINARY_READY |
| M03 | signed_gap_audience_minus_critic | PRELIMINARY_READY |
| M03 | absolute_gap | PRELIMINARY_READY |
| M04 | critic_score | CONDITIONAL_MULTI_MEMBERSHIP |
| M04 | audience_score | CONDITIONAL_MULTI_MEMBERSHIP |
| M04 | signed_gap_audience_minus_critic | CONDITIONAL_MULTI_MEMBERSHIP |
| M04 | absolute_gap | CONDITIONAL_MULTI_MEMBERSHIP |
| M05 | critic_score | PRELIMINARY_READY |
| M05 | audience_score | PRELIMINARY_READY |
| M05 | signed_gap_audience_minus_critic | PRELIMINARY_READY |
| M05 | absolute_gap | PRELIMINARY_READY |
| M06 | critic_score | PRELIMINARY_READY |
| M06 | audience_score | PRELIMINARY_READY |
| M06 | signed_gap_audience_minus_critic | PRELIMINARY_READY |
| M06 | absolute_gap | PRELIMINARY_READY |

## Entity grouping audit

| Entity role | Films covered | Unique entities | Recurring entities (>=2) |
|---|---:|---:|---:|
| actor | 13,109 | 59,947 | 15,338 |
| director | 13,177 | 7,454 | 2,500 |
| genre | 13,179 | 24 | 23 |
| production_company | 12,440 | 13,793 | 4,626 |
| writer | 12,614 | 15,924 | 4,598 |

## Audit issues

- No flagged structural issues

## Interpretation and limitations

- Score and disagreement analyses use only valid observed outcomes; this audit never imputes outcome labels.
- Derived gaps use `audience_score - critic_score`; absolute gaps require both scores.
- Film-level observations must remain unique; entity links cannot be directly treated as independent film rows.
- Names are not equivalent to unique person/company identifiers; examine ID coverage before hierarchical fitting.
- A director/actor/writer/company may appear alongside other entities on the same film; multi-membership matters.
- Release year 2023 reflects the April 12 snapshot and is incomplete, even in a non-chronological analysis.
- Discovery of hypotheses and confirmatory inference remain separate even though chronological forecasting is no longer required.
- Predictor-circularity and target-derived features must be reviewed in Chapter 2.2.
- `PRELIMINARY_READY` signifies a basic data screen, **not** permission to report valid coefficients or model adequacy.

## Files

`chapter2_1_feature_inventory.csv`, `chapter2_1_outcome_coverage.csv`,
`chapter2_1_entity_group_coverage.csv`, `chapter2_model_registry_v01.csv`,
`chapter2_1_qa_checks.csv`, `chapter2_1_audit_summary.json`
