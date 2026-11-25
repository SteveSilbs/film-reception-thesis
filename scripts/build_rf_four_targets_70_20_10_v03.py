from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# =============================================================================
# CONFIGURATION
# =============================================================================

ROOT = Path(".").resolve()

INPUT = (
    ROOT
    / "data/processed/"
      "dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet"
)

V01_DIR = (
    ROOT
    / "reports/rf_four_targets_70_20_10_v01"
)

V01_ARTIFACT = (
    V01_DIR
    / "rf_four_targets_70_20_10_v01.joblib"
)

V02_DIR = (
    ROOT
    / "reports/rf_four_targets_70_20_10_v02"
)

V02_ABLATION = (
    V02_DIR
    / "rf_v02_ablation_results.csv"
)

OUTPUT_DIR = (
    ROOT
    / "reports/rf_four_targets_70_20_10_v03"
)

EXPECTED_ROWS = 13180

TARGETS = [
    "critic_score",
    "audience_score",
    "score_gap",
    "absolute_gap",
]

NEW_TIMING_FEATURES = [
    "us_theatrical_release_day_of_year_sin",
    "us_theatrical_release_day_of_year_cos",
]

# Predetermined before inspecting v0.3 results.
# Seed 163 deliberately reproduces v0.1/v0.2.
SEEDS = [
    163,
    271,
    397,
    503,
    617,
    733,
    859,
    977,
    1091,
    1213,
]

BOOTSTRAP_REPS = 5000
BOOTSTRAP_SEED = 20261003


# =============================================================================
# BASIC HELPERS
# =============================================================================

def sha256_file(path: Path) -> str:

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def make_encoder():

    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )

    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=False,
        )


def make_preprocessor(
    numeric_features,
    categorical_features,
):

    numeric = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
        ]
    )

    categorical = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="__MISSING__",
                ),
            ),
            (
                "onehot",
                make_encoder(),
            ),
        ]
    )

    return ColumnTransformer(
        [
            (
                "num",
                numeric,
                numeric_features,
            ),
            (
                "cat",
                categorical,
                categorical_features,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def make_rf(
    cfg,
    n_estimators,
    seed,
):

    return RandomForestRegressor(
        n_estimators=n_estimators,
        criterion="squared_error",

        max_depth=cfg[
            "max_depth"
        ],

        min_samples_leaf=cfg[
            "min_samples_leaf"
        ],

        max_features=cfg[
            "max_features"
        ],

        max_samples=cfg[
            "max_samples"
        ],

        bootstrap=True,

        random_state=seed,

        n_jobs=-1,
    )


def metrics(
    y_true,
    y_pred,
):

    return {
        "mae": float(
            mean_absolute_error(
                y_true,
                y_pred,
            )
        ),

        "rmse": float(
            np.sqrt(
                mean_squared_error(
                    y_true,
                    y_pred,
                )
            )
        ),

        "median_ae": float(
            median_absolute_error(
                y_true,
                y_pred,
            )
        ),

        "r2": float(
            r2_score(
                y_true,
                y_pred,
            )
        ),
    }


# =============================================================================
# FEATURE FAMILY DEFINITIONS
# =============================================================================

def feature_family(
    feature: str,
) -> str:

    if feature in NEW_TIMING_FEATURES:
        return "us_theatrical_seasonality"

    if feature == "release_year":
        return "release_year"

    if feature == "tmdb_release_pattern":
        return "release_pattern"

    if feature == "mpa_rating_group":
        return "mpa"

    if feature.startswith(
        "rating_content"
    ):
        return "mpa"

    if feature.startswith(
        "genre_"
    ):
        return "genre"

    if feature in {
        "runtime_minutes",
        "runtime_minutes_squared",
    }:
        return "runtime"

    if feature in {
        "language_english",
        "language_missing",
        "language_base",
    }:
        return "language"

    if feature in {
        "director_count",
        "writer_count",
        "principal_cast_count",
    }:
        return "personnel_counts"

    personnel_tokens = [
        "_prior_corpus_",
        "_share_with_prior_",
        "_age_mean_years",
        "_age_known_share",
    ]

    if any(
        x in feature
        for x in personnel_tokens
    ):
        return "personnel_history"

    low = feature.lower()

    if (
        (
            "release" in low
            or "month" in low
            or "day_of_week" in low
            or "dow" in low
        )
        and (
            low.endswith("_sin")
            or low.endswith("_cos")
        )
    ):
        return "legacy_timing"

    return "other"


def is_core_like(
    feature: str,
) -> bool:

    if feature in {
        "release_year",
        "runtime_minutes",
        "genre_count",
        "language_english",
        "language_missing",
        "mpa_rating_group",
        "tmdb_release_pattern",
        "director_count",
        "writer_count",
        "principal_cast_count",
    }:
        return True

    if feature.startswith(
        "genre_"
    ):
        return True

    if (
        feature_family(feature)
        == "legacy_timing"
    ):
        return True

    return False


# =============================================================================
# CONTRAST DEFINITIONS
#
# Every contrast is:
#
#     MAE(reference) - MAE(feature-retaining/enriched model)
#
# Positive = retained/added information improved prediction.
# =============================================================================

CONTRAST_SPECS = OrderedDict(
    [
        (
            "all_enrichment_vs_core_like",
            (
                "core_like_only",
                "all_enriched",
            ),
        ),
        (
            "us_timing_added_to_core",
            (
                "core_like_only",
                "core_plus_us_timing",
            ),
        ),
        (
            "us_timing_drop_from_all",
            (
                "all_minus_us_timing",
                "all_enriched",
            ),
        ),
        (
            "release_year_drop_from_all",
            (
                "all_minus_release_year",
                "all_enriched",
            ),
        ),
        (
            "mpa_drop_from_all",
            (
                "all_minus_mpa",
                "all_enriched",
            ),
        ),
        (
            "personnel_history_drop_from_all",
            (
                "all_minus_personnel_history",
                "all_enriched",
            ),
        ),
        (
            "release_pattern_drop_from_all",
            (
                "all_minus_release_pattern",
                "all_enriched",
            ),
        ),
    ]
)


# =============================================================================
# BOOTSTRAP HELPERS
# =============================================================================

def row_bootstrap_mae(
    error_vectors,
    reps,
    seed,
    chunk_size=250,
):
    """
    Paired nonparametric bootstrap over validation films.

    Same sampled rows are used for every feature set.
    """

    names = list(
        error_vectors
    )

    n = len(
        next(
            iter(
                error_vectors.values()
            )
        )
    )

    out = {
        name:
            np.empty(
                reps,
                dtype=float,
            )
        for name in names
    }

    rng = np.random.default_rng(
        seed
    )

    for start in range(
        0,
        reps,
        chunk_size,
    ):

        stop = min(
            start + chunk_size,
            reps,
        )

        size = (
            stop
            - start
        )

        indices = rng.integers(
            0,
            n,
            size=(
                size,
                n,
            ),
            dtype=np.int32,
        )

        for name, errors in (
            error_vectors.items()
        ):

            out[name][
                start:stop
            ] = (
                errors[
                    indices
                ]
                .mean(
                    axis=1
                )
            )

    return out


def month_cluster_bootstrap_mae(
    error_vectors,
    month_keys,
    reps,
    seed,
):
    """
    Paired cluster bootstrap over validation release months.

    All films within a selected release month travel together.

    This accounts for within-month dependence more conservatively
    than treating every film as fully independent.
    """

    month_keys = np.asarray(
        month_keys
    )

    unique_months = np.unique(
        month_keys
    )

    month_index = {
        month:
            i
        for i, month
        in enumerate(
            unique_months
        )
    }

    group_id = np.array(
        [
            month_index[m]
            for m in month_keys
        ],
        dtype=int,
    )

    n_months = len(
        unique_months
    )

    counts = np.bincount(
        group_id,
        minlength=n_months,
    ).astype(float)

    error_sums = {}

    for name, errors in (
        error_vectors.items()
    ):

        error_sums[name] = (
            np.bincount(
                group_id,
                weights=errors,
                minlength=n_months,
            )
        )

    rng = np.random.default_rng(
        seed
    )

    sampled_months = rng.integers(
        0,
        n_months,
        size=(
            reps,
            n_months,
        ),
        dtype=np.int32,
    )

    sampled_counts = (
        counts[
            sampled_months
        ]
        .sum(
            axis=1
        )
    )

    out = {}

    for name in error_vectors:

        sampled_error_sum = (
            error_sums[
                name
            ][
                sampled_months
            ]
            .sum(
                axis=1
            )
        )

        out[name] = (
            sampled_error_sum
            / sampled_counts
        )

    return out


# =============================================================================
# MAIN
# =============================================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print(
        "DMC RANDOM FOREST v0.3"
    )
    print(
        "SEED STABILITY + PAIRED BOOTSTRAP UNCERTAINTY"
    )
    print("=" * 78)

    for path in [
        INPUT,
        V01_ARTIFACT,
        V02_ABLATION,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                path
            )

    # =========================================================================
    # LOAD FROZEN DESIGN
    # =========================================================================

    artifact = joblib.load(
        V01_ARTIFACT
    )

    selected_features = list(
        artifact[
            "selected_features"
        ]
    )

    numeric_features_all = list(
        artifact[
            "numeric_features"
        ]
    )

    categorical_features_all = list(
        artifact[
            "categorical_features"
        ]
    )

    selected_configs = artifact[
        "selected_configs"
    ]

    split_date_col = artifact[
        "split_date_column"
    ]

    train_end = pd.Timestamp(
        artifact[
            "train_end_date"
        ]
    )

    validation_end = pd.Timestamp(
        artifact[
            "validation_end_date"
        ]
    )

    example_model = next(
        iter(
            artifact[
                "models"
            ].values()
        )
    )

    n_estimators = int(
        example_model.n_estimators
    )

    print(
        f"Frozen tree count: "
        f"{n_estimators}"
    )

    print(
        f"Training cutoff: "
        f"{train_end.date()}"
    )

    print(
        f"Validation cutoff: "
        f"{validation_end.date()}"
    )

    print(
        f"Predetermined RF seeds: "
        f"{len(SEEDS)}"
    )

    print(
        f"Bootstrap replications: "
        f"{BOOTSTRAP_REPS:,}"
    )

    print(
        "Hyperparameter tuning in v0.3: NO"
    )

    # =========================================================================
    # LOAD DATA AND RECONSTRUCT SPLIT
    # =========================================================================

    df = pd.read_parquet(
        INPUT
    ).copy()

    if len(df) != EXPECTED_ROWS:

        raise RuntimeError(
            f"Expected {EXPECTED_ROWS:,} rows; "
            f"found {len(df):,}."
        )

    if split_date_col not in df.columns:

        raise KeyError(
            split_date_col
        )

    df[
        "_split_date"
    ] = pd.to_datetime(
        df[
            split_date_col
        ],
        errors="raise",
    ).dt.normalize()

    train_mask = (
        df[
            "_split_date"
        ]
        <= train_end
    )

    validation_mask = (
        (
            df[
                "_split_date"
            ]
            > train_end
        )
        & (
            df[
                "_split_date"
            ]
            <= validation_end
        )
    )

    test_mask = (
        df[
            "_split_date"
        ]
        > validation_end
    )

    train = df.loc[
        train_mask
    ].copy()

    validation = df.loc[
        validation_mask
    ].copy()

    test_count = int(
        test_mask.sum()
    )

    print()
    print("SPLIT RECONSTRUCTION")

    print(
        f"  Train      : "
        f"{len(train):,}"
    )

    print(
        f"  Validation : "
        f"{len(validation):,}"
    )

    print(
        f"  Test       : "
        f"{test_count:,}"
    )

    if (
        len(train) != 9226
        or len(validation) != 2642
        or test_count != 1312
    ):

        raise RuntimeError(
            "Frozen v0.1 split was not reproduced."
        )

    print(
        "  Frozen split reproduction: PASS"
    )

    # =========================================================================
    # CREATE TARGETS ONLY IN DEVELOPMENT DATA
    # =========================================================================

    for frame in [
        train,
        validation,
    ]:

        frame[
            "critic_score"
        ] = pd.to_numeric(
            frame[
                "critic_score"
            ],
            errors="raise",
        )

        frame[
            "audience_score"
        ] = pd.to_numeric(
            frame[
                "audience_score"
            ],
            errors="raise",
        )

        frame[
            "score_gap"
        ] = (
            frame[
                "audience_score"
            ]
            - frame[
                "critic_score"
            ]
        )

        frame[
            "absolute_gap"
        ] = (
            frame[
                "score_gap"
            ]
            .abs()
        )

    # =========================================================================
    # LEAKAGE GUARD
    # =========================================================================

    target_overlap = (
        set(
            TARGETS
        )
        & set(
            selected_features
        )
    )

    if target_overlap:

        raise RuntimeError(
            "TARGET LEAKAGE: "
            + ", ".join(
                sorted(
                    target_overlap
                )
            )
        )

    forbidden_tokens = [
        "critic_score",
        "audience_score",
        "score_gap",
        "absolute_gap",
        "tomatometer",
        "audience_rating",
    ]

    suspicious = [
        c
        for c in selected_features
        if any(
            token in c.lower()
            for token
            in forbidden_tokens
        )
    ]

    if suspicious:

        raise RuntimeError(
            "Potential target-derived predictor: "
            + ", ".join(
                suspicious
            )
        )

    print()
    print(
        "TARGET LEAKAGE CHECK: PASS"
    )

    print(
        "Target columns present in X: 0"
    )

    # =========================================================================
    # RECREATE v0.2 FEATURE SETS
    # =========================================================================

    core_like = [
        c
        for c in selected_features
        if is_core_like(
            c
        )
    ]

    new_timing = [
        c
        for c in selected_features
        if c
        in NEW_TIMING_FEATURES
    ]

    core_plus_timing = list(
        core_like
    )

    for c in new_timing:

        if c not in core_plus_timing:

            core_plus_timing.append(
                c
            )

    FEATURE_SETS = OrderedDict(
        [
            (
                "all_enriched",
                selected_features,
            ),
            (
                "core_like_only",
                core_like,
            ),
            (
                "core_plus_us_timing",
                core_plus_timing,
            ),
            (
                "all_minus_us_timing",
                [
                    c
                    for c in selected_features
                    if c
                    not in new_timing
                ],
            ),
            (
                "all_minus_release_year",
                [
                    c
                    for c in selected_features
                    if c
                    != "release_year"
                ],
            ),
            (
                "all_minus_mpa",
                [
                    c
                    for c in selected_features
                    if feature_family(
                        c
                    )
                    != "mpa"
                ],
            ),
            (
                "all_minus_personnel_history",
                [
                    c
                    for c in selected_features
                    if feature_family(
                        c
                    )
                    != "personnel_history"
                ],
            ),
            (
                "all_minus_release_pattern",
                [
                    c
                    for c in selected_features
                    if feature_family(
                        c
                    )
                    != "release_pattern"
                ],
            ),
        ]
    )

    print()
    print("FEATURE SETS")

    for name, features in (
        FEATURE_SETS.items()
    ):

        print(
            f"  {name:30s} "
            f"{len(features):3d}"
        )

    # =========================================================================
    # PRECOMPUTE TRAINING-ONLY TRANSFORMATIONS
    #
    # The transformation is deterministic and target-independent, so it only
    # needs to be fitted once per feature set.
    # =========================================================================

    transformed = {}

    print()
    print(
        "Preparing frozen feature matrices..."
    )

    for name, features in (
        FEATURE_SETS.items()
    ):

        numeric = [
            c
            for c in features
            if c
            in numeric_features_all
        ]

        categorical = [
            c
            for c in features
            if c
            in categorical_features_all
        ]

        prep = make_preprocessor(
            numeric,
            categorical,
        )

        X_train = train[
            features
        ].copy()

        X_validation = validation[
            features
        ].copy()

        X_train_t = (
            prep.fit_transform(
                X_train
            )
        )

        X_validation_t = (
            prep.transform(
                X_validation
            )
        )

        transformed[
            name
        ] = (
            X_train_t,
            X_validation_t,
        )

        print(
            f"  {name:30s} "
            f"{X_train_t.shape[1]:3d} "
            f"transformed predictors"
        )

    # =========================================================================
    # LOAD v0.2 FOR REPRODUCTION CHECK
    # =========================================================================

    v02 = pd.read_csv(
        V02_ABLATION
    )

    v02_lookup = {
        (
            row[
                "target"
            ],
            row[
                "feature_set"
            ],
        ):
            float(
                row[
                    "validation_mae"
                ]
            )

        for _, row
        in v02.iterrows()
    }

    # =========================================================================
    # MULTI-SEED RANDOM FOREST FITTING
    # =========================================================================

    metric_rows = []

    predictions = {}

    print()
    print("=" * 78)
    print(
        "MULTI-SEED STABILITY FITS"
    )
    print("=" * 78)

    total_fits = (
        len(TARGETS)
        * len(FEATURE_SETS)
        * len(SEEDS)
    )

    completed = 0

    for target in TARGETS:

        print()
        print(
            f"TARGET: {target}"
        )

        y_train = (
            train[
                target
            ]
            .to_numpy(
                dtype=float
            )
        )

        y_validation = (
            validation[
                target
            ]
            .to_numpy(
                dtype=float
            )
        )

        cfg = selected_configs[
            target
        ]

        for seed in SEEDS:

            for (
                feature_set_name,
                features,
            ) in FEATURE_SETS.items():

                completed += 1

                (
                    X_train_t,
                    X_validation_t,
                ) = transformed[
                    feature_set_name
                ]

                model = make_rf(
                    cfg,
                    n_estimators,
                    seed,
                )

                start = time.time()

                model.fit(
                    X_train_t,
                    y_train,
                )

                train_pred = (
                    model.predict(
                        X_train_t
                    )
                )

                validation_pred = (
                    model.predict(
                        X_validation_t
                    )
                )

                train_m = metrics(
                    y_train,
                    train_pred,
                )

                validation_m = metrics(
                    y_validation,
                    validation_pred,
                )

                elapsed = (
                    time.time()
                    - start
                )

                metric_rows.append(
                    {
                        "target":
                            target,

                        "seed":
                            seed,

                        "feature_set":
                            feature_set_name,

                        "train_mae":
                            train_m[
                                "mae"
                            ],

                        "validation_mae":
                            validation_m[
                                "mae"
                            ],

                        "validation_rmse":
                            validation_m[
                                "rmse"
                            ],

                        "validation_median_ae":
                            validation_m[
                                "median_ae"
                            ],

                        "validation_r2":
                            validation_m[
                                "r2"
                            ],

                        "mae_generalization_gap":
                            (
                                validation_m[
                                    "mae"
                                ]
                                - train_m[
                                    "mae"
                                ]
                            ),

                        "fit_seconds":
                            elapsed,
                    }
                )

                predictions[
                    (
                        target,
                        feature_set_name,
                        seed,
                    )
                ] = (
                    validation_pred
                )

                if seed == 163:

                    expected = (
                        v02_lookup[
                            (
                                target,
                                feature_set_name,
                            )
                        ]
                    )

                    difference = abs(
                        validation_m[
                            "mae"
                        ]
                        - expected
                    )

                    if difference > 1e-6:

                        raise RuntimeError(
                            f"v0.2 reproduction failed: "
                            f"{target} / "
                            f"{feature_set_name}. "
                            f"Expected {expected:.10f}; "
                            f"got "
                            f"{validation_m['mae']:.10f}"
                        )

            print(
                f"  seed {seed:4d}: "
                f"{completed:3d}/{total_fits} fits complete"
            )

        print(
            "  seed 163 v0.2 reproduction: PASS"
        )

    seed_metrics = pd.DataFrame(
        metric_rows
    )

    seed_metrics.to_csv(
        OUTPUT_DIR
        / "rf_v03_seed_level_metrics.csv",
        index=False,
    )

    # =========================================================================
    # SEED-LEVEL PAIRED CONTRASTS
    # =========================================================================

    contrast_rows = []

    metric_lookup = {
        (
            row[
                "target"
            ],
            int(
                row[
                    "seed"
                ]
            ),
            row[
                "feature_set"
            ],
        ):
            float(
                row[
                    "validation_mae"
                ]
            )

        for _, row
        in seed_metrics.iterrows()
    }

    for target in TARGETS:

        for seed in SEEDS:

            for contrast, (
                reference_set,
                retained_set,
            ) in CONTRAST_SPECS.items():

                reference_mae = (
                    metric_lookup[
                        (
                            target,
                            seed,
                            reference_set,
                        )
                    ]
                )

                retained_mae = (
                    metric_lookup[
                        (
                            target,
                            seed,
                            retained_set,
                        )
                    ]
                )

                improvement = (
                    reference_mae
                    - retained_mae
                )

                contrast_rows.append(
                    {
                        "target":
                            target,

                        "seed":
                            seed,

                        "contrast":
                            contrast,

                        "reference_feature_set":
                            reference_set,

                        "retained_feature_set":
                            retained_set,

                        "reference_mae":
                            reference_mae,

                        "retained_mae":
                            retained_mae,

                        "mae_improvement_points":
                            improvement,

                        "positive_improvement":
                            bool(
                                improvement > 0
                            ),
                    }
                )

    seed_contrasts = pd.DataFrame(
        contrast_rows
    )

    seed_contrasts.to_csv(
        OUTPUT_DIR
        / "rf_v03_seed_level_contrasts.csv",
        index=False,
    )

    # =========================================================================
    # SEED STABILITY SUMMARY
    # =========================================================================

    stability_rows = []

    for (
        target,
        contrast,
    ), g in seed_contrasts.groupby(
        [
            "target",
            "contrast",
        ],
        observed=True,
    ):

        x = (
            g[
                "mae_improvement_points"
            ]
            .to_numpy(
                dtype=float
            )
        )

        stability_rows.append(
            {
                "target":
                    target,

                "contrast":
                    contrast,

                "n_seeds":
                    len(x),

                "mean_mae_improvement":
                    float(
                        np.mean(x)
                    ),

                "sd_across_seeds":
                    float(
                        np.std(
                            x,
                            ddof=1,
                        )
                    ),

                "median_mae_improvement":
                    float(
                        np.median(x)
                    ),

                "min_mae_improvement":
                    float(
                        np.min(x)
                    ),

                "max_mae_improvement":
                    float(
                        np.max(x)
                    ),

                "positive_seed_count":
                    int(
                        np.sum(
                            x > 0
                        )
                    ),

                "negative_seed_count":
                    int(
                        np.sum(
                            x < 0
                        )
                    ),

                "zero_seed_count":
                    int(
                        np.sum(
                            x == 0
                        )
                    ),

                "positive_seed_fraction":
                    float(
                        np.mean(
                            x > 0
                        )
                    ),
            }
        )

    seed_stability = pd.DataFrame(
        stability_rows
    )

    seed_stability.to_csv(
        OUTPUT_DIR
        / "rf_v03_seed_stability_summary.csv",
        index=False,
    )

    # =========================================================================
    # SEED-ENSEMBLE VALIDATION PREDICTIONS
    #
    # Mean predictions across the ten predetermined RF seeds.
    # =========================================================================

    ensemble_metric_rows = []

    ensemble_predictions = {}

    prediction_output_rows = []

    id_candidates = [
        "film_id",
        "imdb_id",
        "title",
        split_date_col,
        "release_year",
    ]

    id_cols = [
        c
        for c in id_candidates
        if c in validation.columns
    ]

    validation_ids = (
        validation[
            id_cols
        ]
        .reset_index(
            drop=True
        )
    )

    for target in TARGETS:

        y_validation = (
            validation[
                target
            ]
            .to_numpy(
                dtype=float
            )
        )

        for feature_set_name in (
            FEATURE_SETS
        ):

            seed_matrix = np.column_stack(
                [
                    predictions[
                        (
                            target,
                            feature_set_name,
                            seed,
                        )
                    ]
                    for seed in SEEDS
                ]
            )

            ensemble_pred = (
                seed_matrix.mean(
                    axis=1
                )
            )

            ensemble_predictions[
                (
                    target,
                    feature_set_name,
                )
            ] = ensemble_pred

            m = metrics(
                y_validation,
                ensemble_pred,
            )

            ensemble_metric_rows.append(
                {
                    "target":
                        target,

                    "feature_set":
                        feature_set_name,

                    "validation_mae":
                        m[
                            "mae"
                        ],

                    "validation_rmse":
                        m[
                            "rmse"
                        ],

                    "validation_median_ae":
                        m[
                            "median_ae"
                        ],

                    "validation_r2":
                        m[
                            "r2"
                        ],

                    "n_seed_models":
                        len(SEEDS),
                }
            )

            block = (
                validation_ids
                .copy()
            )

            block[
                "target"
            ] = target

            block[
                "feature_set"
            ] = feature_set_name

            block[
                "actual"
            ] = y_validation

            block[
                "seed_ensemble_prediction"
            ] = ensemble_pred

            block[
                "absolute_error"
            ] = np.abs(
                y_validation
                - ensemble_pred
            )

            prediction_output_rows.append(
                block
            )

    ensemble_metrics = pd.DataFrame(
        ensemble_metric_rows
    )

    ensemble_metrics.to_csv(
        OUTPUT_DIR
        / "rf_v03_seed_ensemble_metrics.csv",
        index=False,
    )

    ensemble_prediction_output = pd.concat(
        prediction_output_rows,
        ignore_index=True,
    )

    ensemble_prediction_output.to_csv(
        OUTPUT_DIR
        / "rf_v03_seed_ensemble_validation_predictions.csv.gz",
        index=False,
        compression="gzip",
    )

    # =========================================================================
    # PAIRED BOOTSTRAP OF SEED-ENSEMBLE PREDICTIONS
    #
    # TWO VERSIONS:
    #
    # 1. Film-level paired bootstrap
    # 2. Release-month cluster bootstrap
    #
    # Both operate ONLY on the validation period.
    # =========================================================================

    bootstrap_rows = []

    month_keys = (
        validation[
            "_split_date"
        ]
        .dt.to_period(
            "M"
        )
        .astype(str)
        .to_numpy()
    )

    print()
    print("=" * 78)
    print(
        "PAIRED VALIDATION BOOTSTRAP"
    )
    print("=" * 78)

    for target_index, target in enumerate(
        TARGETS
    ):

        y = (
            validation[
                target
            ]
            .to_numpy(
                dtype=float
            )
        )

        error_vectors = {}

        for feature_set_name in (
            FEATURE_SETS
        ):

            pred = (
                ensemble_predictions[
                    (
                        target,
                        feature_set_name,
                    )
                ]
            )

            error_vectors[
                feature_set_name
            ] = np.abs(
                y
                - pred
            )

        row_boot = row_bootstrap_mae(
            error_vectors=error_vectors,
            reps=BOOTSTRAP_REPS,
            seed=(
                BOOTSTRAP_SEED
                + target_index
            ),
        )

        month_boot = (
            month_cluster_bootstrap_mae(
                error_vectors=error_vectors,
                month_keys=month_keys,
                reps=BOOTSTRAP_REPS,
                seed=(
                    BOOTSTRAP_SEED
                    + 1000
                    + target_index
                ),
            )
        )

        print()
        print(
            f"TARGET: {target}"
        )

        for contrast, (
            reference_set,
            retained_set,
        ) in CONTRAST_SPECS.items():

            point = (
                error_vectors[
                    reference_set
                ].mean()
                - error_vectors[
                    retained_set
                ].mean()
            )

            row_delta = (
                row_boot[
                    reference_set
                ]
                - row_boot[
                    retained_set
                ]
            )

            month_delta = (
                month_boot[
                    reference_set
                ]
                - month_boot[
                    retained_set
                ]
            )

            row_low, row_high = (
                np.percentile(
                    row_delta,
                    [
                        2.5,
                        97.5,
                    ],
                )
            )

            month_low, month_high = (
                np.percentile(
                    month_delta,
                    [
                        2.5,
                        97.5,
                    ],
                )
            )

            bootstrap_rows.append(
                {
                    "target":
                        target,

                    "contrast":
                        contrast,

                    "reference_feature_set":
                        reference_set,

                    "retained_feature_set":
                        retained_set,

                    "ensemble_point_improvement":
                        float(
                            point
                        ),

                    "film_bootstrap_ci_low":
                        float(
                            row_low
                        ),

                    "film_bootstrap_ci_high":
                        float(
                            row_high
                        ),

                    "film_bootstrap_prob_positive":
                        float(
                            np.mean(
                                row_delta > 0
                            )
                        ),

                    "month_cluster_ci_low":
                        float(
                            month_low
                        ),

                    "month_cluster_ci_high":
                        float(
                            month_high
                        ),

                    "month_cluster_prob_positive":
                        float(
                            np.mean(
                                month_delta > 0
                            )
                        ),

                    "bootstrap_reps":
                        BOOTSTRAP_REPS,
                }
            )

            print(
                f"  {contrast:38s} "
                f"point={point:+.4f} "
                f"film95=[{row_low:+.4f}, {row_high:+.4f}] "
                f"month95=[{month_low:+.4f}, {month_high:+.4f}]"
            )

    bootstrap_summary = pd.DataFrame(
        bootstrap_rows
    )

    # =========================================================================
    # MERGE SEED STABILITY + BOOTSTRAP RESULTS
    # =========================================================================

    final_stability = (
        seed_stability
        .merge(
            bootstrap_summary,
            on=[
                "target",
                "contrast",
            ],
            how="one_to_one",
            validate="one_to_one",
        )
    )

    def classify(
        row,
    ):

        seed_fraction = (
            row[
                "positive_seed_fraction"
            ]
        )

        film_low = (
            row[
                "film_bootstrap_ci_low"
            ]
        )

        film_high = (
            row[
                "film_bootstrap_ci_high"
            ]
        )

        month_low = (
            row[
                "month_cluster_ci_low"
            ]
        )

        month_high = (
            row[
                "month_cluster_ci_high"
            ]
        )

        # Positive result must survive:
        #   - >=80% of RF seeds
        #   - film bootstrap
        #   - month-cluster bootstrap
        if (
            seed_fraction >= 0.80
            and film_low > 0
            and month_low > 0
        ):
            return (
                "stable_positive"
            )

        # Negative result must show the corresponding opposite pattern.
        if (
            seed_fraction <= 0.20
            and film_high < 0
            and month_high < 0
        ):
            return (
                "stable_negative"
            )

        return (
            "mixed_or_uncertain"
        )

    final_stability[
        "stability_class"
    ] = final_stability.apply(
        classify,
        axis=1,
    )

    final_stability.to_csv(
        OUTPUT_DIR
        / "rf_v03_bootstrap_stability_results.csv",
        index=False,
    )

    bootstrap_summary.to_csv(
        OUTPUT_DIR
        / "rf_v03_bootstrap_contrast_intervals.csv",
        index=False,
    )

    # =========================================================================
    # COMPACT TARGET × CONTRAST MATRIX
    # =========================================================================

    compact = (
        final_stability[
            [
                "target",
                "contrast",
                "mean_mae_improvement",
                "sd_across_seeds",
                "positive_seed_fraction",
                "ensemble_point_improvement",
                "film_bootstrap_ci_low",
                "film_bootstrap_ci_high",
                "month_cluster_ci_low",
                "month_cluster_ci_high",
                "stability_class",
            ]
        ]
        .sort_values(
            [
                "target",
                "contrast",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    compact.to_csv(
        OUTPUT_DIR
        / "rf_v03_compact_stability_table.csv",
        index=False,
    )

    # =========================================================================
    # SUMMARY JSON
    # =========================================================================

    summary = {
        "version":
            "rf_four_targets_70_20_10_v0.3",

        "phase_type":
            "random_forest_seed_stability_and_validation_bootstrap",

        "input":
            str(INPUT),

        "input_sha256":
            sha256_file(
                INPUT
            ),

        "v01_artifact":
            str(
                V01_ARTIFACT
            ),

        "v01_artifact_sha256":
            sha256_file(
                V01_ARTIFACT
            ),

        "v02_ablation":
            str(
                V02_ABLATION
            ),

        "v02_ablation_sha256":
            sha256_file(
                V02_ABLATION
            ),

        "train_rows":
            int(
                len(train)
            ),

        "validation_rows":
            int(
                len(validation)
            ),

        "untouched_test_rows":
            test_count,

        "test_scored":
            False,

        "test_predictions_generated":
            False,

        "new_hyperparameter_search":
            False,

        "rf_seeds":
            SEEDS,

        "n_rf_seeds":
            len(SEEDS),

        "trees_per_model":
            n_estimators,

        "n_fixed_rf_fits":
            total_fits,

        "bootstrap_reps":
            BOOTSTRAP_REPS,

        "bootstrap_methods": [
            "paired_film_level",
            "paired_release_month_cluster",
        ],

        "stability_rule": {
            "stable_positive":
                (
                    ">=80% positive seed contrasts "
                    "and both 95% bootstrap intervals > 0"
                ),

            "stable_negative":
                (
                    "<=20% positive seed contrasts "
                    "and both 95% bootstrap intervals < 0"
                ),

            "otherwise":
                "mixed_or_uncertain",
        },

        "results":
            compact.to_dict(
                orient="records"
            ),
    }

    (
        OUTPUT_DIR
        / "rf_v03_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    # =========================================================================
    # CLOSEOUT
    # =========================================================================

    print()
    print("=" * 78)
    print(
        "PASS — RANDOM FOREST v0.3 COMPLETE"
    )
    print("=" * 78)

    print()
    print(
        f"Fixed RF fits completed: "
        f"{total_fits}"
    )

    print(
        f"RF seeds: "
        f"{len(SEEDS)}"
    )

    print(
        f"Film-level bootstrap reps: "
        f"{BOOTSTRAP_REPS:,}"
    )

    print(
        f"Month-cluster bootstrap reps: "
        f"{BOOTSTRAP_REPS:,}"
    )

    print()
    print(
        "v0.2 seed-163 reproduction: PASS"
    )

    print(
        "New hyperparameter tuning: NO"
    )

    print(
        "Final 10% test rescored: NO"
    )

    print(
        "Target leakage detected: NO"
    )

    print()
    print(
        "STABILITY CLASS COUNTS"
    )

    print(
        final_stability[
            "stability_class"
        ]
        .value_counts()
        .to_string()
    )

    print()
    print(
        "COMPACT STABILITY RESULTS"
    )

    show = (
        compact[
            [
                "target",
                "contrast",
                "mean_mae_improvement",
                "positive_seed_fraction",
                "film_bootstrap_ci_low",
                "film_bootstrap_ci_high",
                "month_cluster_ci_low",
                "month_cluster_ci_high",
                "stability_class",
            ]
        ]
    )

    print(
        show.to_string(
            index=False
        )
    )

    print()
    print(
        "Interpretation:"
    )

    print(
        "  Positive MAE improvement = retained/added information improved prediction."
    )

    print(
        "  stable_positive = effect survives RF seeds and both bootstrap checks."
    )

    print(
        "  stable_negative = omission consistently improves prediction."
    )

    print(
        "  mixed_or_uncertain = effect is not robust enough for a strong conclusion."
    )

    print()
    print(
        f"Reports:\n  "
        f"{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
