# Phase 1C v0.1.1 Closeout

Phase 1C is closed as the experimental-design freeze for the provisional 13,180-film corpus.

The frozen chronology is:

- training: 1970–2014 (9,002 films)
- validation: 2015–2018 (2,297 films)
- final test: 2019–2023 (1,881 films)

The preferred split passed all predeclared sample/class-support criteria before model fitting. Random train/test splitting is prohibited in the primary workflow. The four expanding inner temporal folds remain entirely within 1970–2014.

Primary task: three-class critic/audience gap direction at ±10 points, optimized by macro F1.

Secondary tasks: continuous audience-minus-critic score-gap regression, optimized by MAE, and binary polarization classification, optimized by balanced accuracy.

The 2019–2023 test period is reserved for one final evaluation after model family, hyperparameters, preprocessing, and other specification choices have been frozen. Phase 2A is permitted to use only the 1970–2014 training era and the frozen inner temporal folds.
