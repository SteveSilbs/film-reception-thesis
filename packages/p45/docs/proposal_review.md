# Proposal Review

## Strengths

The proposal has a coherent applied question: quantify characteristics associated with critic–audience disagreement and build a three-class classifier. The deliverables are appropriately layered: an enriched dataset, exploratory analysis, and a predictive model.

## Issues to resolve before modeling

### 1. Define the target mathematically
The proposal names three groups but does not specify their boundaries. Use:

`gap = Rotten Tomatoes audience score - Rotten Tomatoes critic score`

Choose a primary threshold and run sensitivity analyses across alternate thresholds.

### 2. Separate association from prediction
The proposal contains two distinct goals:
- explanatory: identify characteristics associated with disagreement;
- predictive: estimate a film's class before release.

Association does not establish that changing a film parameter will causally change reception.

### 3. Prevent post-release leakage
If the use case is pre-release prediction, the primary model should not use critic review language, audience review language, final box office, awards, or later popularity metrics.

### 4. Historical score availability is the critical data risk
The FiveThirtyEight Fandango dataset is a small snapshot, not a 1970-present corpus. A documented, permitted source for Rotten Tomatoes critic and audience scores over the intended historical period is required.

### 5. Operationalize "American Feature Film releases"
Explicitly define:
- feature-length threshold;
- theatrical vs streaming-only;
- U.S. production vs U.S. theatrical release;
- documentaries;
- rereleases;
- concert films;
- animation;
- foreign-language U.S. releases;
- direct-to-video;
- missing-score handling.

### 6. Account for time
Use temporal validation rather than relying only on random splits.

### 7. Evaluate imbalance and calibration
Report class counts, macro F1, balanced accuracy, per-class precision/recall, confusion matrix, and calibrated probability quality.

### 8. Interpretability
Use coefficients/permutation importance carefully; correlated metadata can make naive feature rankings misleading.

## Minimum viable defensible thesis

1. transparent reproducible corpus;
2. defensible target definition;
3. leakage-free baselines;
4. temporal out-of-sample validation;
5. sensitivity analyses;
6. explicit limitations.
