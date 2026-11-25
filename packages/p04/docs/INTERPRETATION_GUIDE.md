# Interpretation Guide — Chapter 2.2 v0.8

**Distinguish these three samples:**
- v0.6–v0.7 *training OOF* results compare candidate estimators under grouped 3-fold cross-validation in 9,002 training films. Do not call these test or independent validation results.
- v0.3 and v0.4 *validation* results describe generalization to 2,297 later/held-out films, but the validation set has now been inspected in multiple phases and should not be treated as pristine.
- 1,881 *final test* films were not transformed or scored by Chapter 2.2; however they were evaluated in other thesis branches. No new evaluation is authorized by these artifacts.

**R²:** Positive ~0.08 represents modest explained variance relative to validation-mean benchmark; negative gap R² represents worse mean squared error than constant prediction of validation mean. This does not mean no individual plot terms correlate with outcomes.

**MAE:** Units are percentage-point differences on a 0–100 reception scale, or signed difference scale for the gap. A 0.29-point model MAE gain is small compared to 23–24 points overall critic-score MAE.

**Bootstrap:** Paired cluster resampling preserves identical description groups; 2,000 resamples yield descriptive percentile intervals around pooled OOF MAE differences. Post-selection comparator choice and non-time-forward CV exclude formal predictive-accuracy significance claims.

**Temporal shift:** Training/validation mean differences are descriptive; causes were not identified. Most prominent is signed-gap reversal (+3.815 to −2.966). Do not claim this shift caused the entire validation performance deficit.

**Absolute gap:** abs(predicted audience - predicted critic) is NOT mathematically the conditional expected absolute outcome gap. The directly modeled absolute gap is the appropriate tested regression outcome, but remains weak.

**Text source:** Source selection and hashes establish the integrity of this *cached* corpus; they do not establish pre-release creation or publication date.

**Study closeout:** `TRAIN_ONLY_REFERENCE_FREEZE_NO_NEW_MODEL`. No model was promoted under the >=1% point gain rule. Future work requires a separately specified research question and experimental plan.
