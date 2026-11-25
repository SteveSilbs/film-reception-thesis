# Phase 2C v0.1 Closeout — Primary Final Test Consumed

Phase 2C is closed as the one-time primary evaluation of the three model specifications frozen by Phase 2B.

The locked specifications were refit on the combined 1970–2018 development period (11,299 films) and evaluated on the previously sealed 2019–2023 final-test period (1,881 films). The deterministic rebuild and output-hash verification passed.

Primary Phase 2C results recorded by the completed run were:

- Primary ±10 reception-direction classification: histogram gradient boosting, macro-F1 = **0.420171**.
- Secondary polarization classification: histogram gradient boosting, balanced accuracy = **0.520039**.
- Secondary continuous score-gap regression: histogram gradient boosting, MAE = **19.267173**.

These values are the authoritative primary final-test results. They may be reproduced deterministically, but they may not be used to retune hyperparameters, replace model families, alter features, tune thresholds, or redefine the primary analysis. Any later model changes are sensitivity, robustness, or exploratory work.

Phase 3A consumes only frozen predictions, existing metrics, and preexisting metadata for interpretation. It performs no model fitting.
