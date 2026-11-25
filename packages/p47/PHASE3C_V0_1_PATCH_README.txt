Phase 3C v0.1 — narrow post-primary probability/decision closeout

Purpose
- Final bounded modeling closeout after the consumed Phase 2C primary test.
- Zero estimator refits.
- Validation-only calibration/threshold parameter selection, transported unchanged to final test.
- Transport is across the same frozen specification with an enlarged estimator training window (1970-2014 -> 1970-2018); this is explicitly reported as a limitation.

Executed analyses
1. Primary three-class scalar temperature scaling, fit on 2015-2018 validation log loss.
2. Polarization monotonic logistic recalibration, fit on 2015-2018 validation log loss.
3. Polarization threshold selected on 2015-2018 validation balanced accuracy from fixed 0.05-0.95 grid.
4. Transport-only evaluation on 2019-2023; no final-test threshold curve/search.

Hard safeguards
- Phase 2C official results remain authoritative.
- No HGB/model refits, feature changes, hyperparameter tuning, class weights, model-family search, calibration-method search, or final-test parameter selection.
- Primary temperature scaling must preserve every argmax class prediction.
- After Phase 3C, ordinary model development is closed.

Run
  python scripts/verify_phase3b_v01_outputs.py
  python -m pytest -q
  python scripts/build_phase3c_closeout_v01.py
  python scripts/verify_phase3c_v01_outputs.py
