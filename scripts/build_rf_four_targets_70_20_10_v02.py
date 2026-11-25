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

V01_RESULTS = (
    V01_DIR
    / "rf_v01_validation_candidate_results.csv"
)

OUTPUT_DIR = (
    ROOT
    / "reports/rf_four_targets_70_20_10_v02"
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

PERMUTATION_REPEATS = 10


# =============================================================================
# HELPERS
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


def encoder():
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
                encoder(),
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


def regression_metrics(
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
# FEATURE CLASSIFICATION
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

    if feature == "runtime_minutes":
        return "runtime"

    if feature == "runtime_minutes_squared":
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

    personnel_history_tokens = [
        "_prior_corpus_",
        "_share_with_prior_",
        "_age_mean_years",
        "_age_known_share",
    ]

    if any(
        token in feature
        for token in personnel_history_tokens
    ):
        return "personnel_history"

    # Legacy cyclical timing variables, if they survived into v0.1.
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
    """
    Approximate the original core structural predictor set,
    restricted to variables that actually entered RF v0.1.

    Explicitly excludes:
      - new v0.5.1 U.S. timing
      - richer language_base
      - runtime squared
      - rating-content lexical indicators
      - personnel-history / ages
    """

    if feature == "release_year":
        return True

    if feature == "runtime_minutes":
        return True

    if feature == "genre_count":
        return True

    if feature.startswith(
        "genre_"
    ):
        return True

    if feature in {
        "language_english",
        "language_missing",
        "mpa_rating_group",
        "tmdb_release_pattern",
        "director_count",
        "writer_count",
        "principal_cast_count",
    }:
        return True

    fam = feature_family(
        feature
    )

    if fam == "legacy_timing":
        return True

    return False


def raw_feature_from_transformed(
    transformed_name,
    numeric_features,
    categorical_features,
):
    if transformed_name.startswith(
        "num__"
    ):
        return transformed_name[5:]

    if transformed_name.startswith(
        "cat__"
    ):
        rest = transformed_name[5:]

        # Longest first avoids accidental prefix collisions.
        for raw in sorted(
            categorical_features,
            key=len,
            reverse=True,
        ):
            if (
                rest == raw
                or rest.startswith(
                    raw + "_"
                )
            ):
                return raw

    return transformed_name


# =============================================================================
# RANDOM FOREST BUILDER
# =============================================================================

def make_rf(
    cfg,
    n_estimators,
    random_state,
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
        random_state=random_state,
        n_jobs=-1,
    )


# =============================================================================
# RAW-FEATURE PERMUTATION IMPORTANCE
# =============================================================================

def raw_permutation_importance(
    *,
    target,
    X_validation,
    y_validation,
    preprocessor,
    model,
    selected_features,
    repeats,
    seed,
):

    baseline_pred = model.predict(
        preprocessor.transform(
            X_validation
        )
    )

    baseline_mae = mean_absolute_error(
        y_validation,
        baseline_pred,
    )

    rows = []

    for feature_index, feature in enumerate(
        selected_features
    ):

        deltas = []

        rng = np.random.default_rng(
            seed
            + feature_index * 1000
        )

        original = (
            X_validation[
                feature
            ]
            .to_numpy(
                copy=True
            )
        )

        for _ in range(
            repeats
        ):
            permutation = rng.permutation(
                len(
                    X_validation
                )
            )

            Xp = X_validation.copy()

            Xp[
                feature
            ] = original[
                permutation
            ]

            pred = model.predict(
                preprocessor.transform(
                    Xp
                )
            )

            permuted_mae = (
                mean_absolute_error(
                    y_validation,
                    pred,
                )
            )

            deltas.append(
                permuted_mae
                - baseline_mae
            )

        rows.append(
            {
                "target":
                    target,

                "feature":
                    feature,

                "feature_family":
                    feature_family(
                        feature
                    ),

                "baseline_validation_mae":
                    baseline_mae,

                "mean_mae_increase":
                    float(
                        np.mean(
                            deltas
                        )
                    ),

                "std_mae_increase":
                    float(
                        np.std(
                            deltas,
                            ddof=1,
                        )
                    )
                    if len(deltas) > 1
                    else 0.0,

                "min_mae_increase":
                    float(
                        np.min(
                            deltas
                        )
                    ),

                "max_mae_increase":
                    float(
                        np.max(
                            deltas
                        )
                    ),

                "repeats":
                    repeats,
            }
        )

    return pd.DataFrame(
        rows
    )


# =============================================================================
# GROUPED-FAMILY PERMUTATION IMPORTANCE
# =============================================================================

def grouped_permutation_importance(
    *,
    target,
    X_validation,
    y_validation,
    preprocessor,
    model,
    selected_features,
    repeats,
    seed,
):

    baseline_pred = model.predict(
        preprocessor.transform(
            X_validation
        )
    )

    baseline_mae = mean_absolute_error(
        y_validation,
        baseline_pred,
    )

    families = OrderedDict()

    for feature in selected_features:

        fam = feature_family(
            feature
        )

        families.setdefault(
            fam,
            [],
        ).append(
            feature
        )

    rows = []

    for family_index, (
        family,
        columns,
    ) in enumerate(
        families.items()
    ):

        deltas = []

        rng = np.random.default_rng(
            seed
            + 500000
            + family_index * 1000
        )

        # Same permutation for every column in a family.
        # This preserves relationships such as sin/cos pairs.
        original = (
            X_validation[
                columns
            ]
            .copy()
            .reset_index(
                drop=True
            )
        )

        for _ in range(
            repeats
        ):

            permutation = rng.permutation(
                len(
                    X_validation
                )
            )

            Xp = X_validation.copy()

            shuffled = (
                original
                .iloc[
                    permutation
                ]
                .reset_index(
                    drop=True
                )
            )

            for col in columns:

                Xp[col] = (
                    shuffled[col]
                    .to_numpy()
                )

            pred = model.predict(
                preprocessor.transform(
                    Xp
                )
            )

            permuted_mae = (
                mean_absolute_error(
                    y_validation,
                    pred,
                )
            )

            deltas.append(
                permuted_mae
                - baseline_mae
            )

        rows.append(
            {
                "target":
                    target,

                "feature_family":
                    family,

                "n_raw_features":
                    len(
                        columns
                    ),

                "raw_features":
                    "|".join(
                        columns
                    ),

                "baseline_validation_mae":
                    baseline_mae,

                "mean_mae_increase":
                    float(
                        np.mean(
                            deltas
                        )
                    ),

                "std_mae_increase":
                    float(
                        np.std(
                            deltas,
                            ddof=1,
                        )
                    )
                    if len(deltas) > 1
                    else 0.0,

                "min_mae_increase":
                    float(
                        np.min(
                            deltas
                        )
                    ),

                "max_mae_increase":
                    float(
                        np.max(
                            deltas
                        )
                    ),

                "repeats":
                    repeats,
            }
        )

    return pd.DataFrame(
        rows
    )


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
        "DMC RANDOM FOREST v0.2"
    )
    print(
        "INTERPRETABILITY + ABLATION + TEMPORAL ROBUSTNESS"
    )
    print("=" * 78)

    for path in [
        INPUT,
        V01_ARTIFACT,
        V01_RESULTS,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    # =========================================================================
    # LOAD FROZEN v0.1 ARTIFACT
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

    random_state = int(
        artifact[
            "random_state"
        ]
    )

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

    # Recover n_estimators from the frozen v0.1 models.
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
        f"Frozen v0.1 tree count: "
        f"{n_estimators}"
    )

    print(
        f"Frozen training cutoff: "
        f"{train_end.date()}"
    )

    print(
        f"Frozen validation cutoff: "
        f"{validation_end.date()}"
    )

    print(
        "Hyperparameter search in v0.2: NO"
    )

    # =========================================================================
    # LOAD / VERIFY MASTER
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

    split_date = pd.to_datetime(
        df[
            split_date_col
        ],
        errors="raise",
    ).dt.normalize()

    # Reconstruct targets only as labels.
    df["critic_score"] = pd.to_numeric(
        df["critic_score"],
        errors="raise",
    )

    df["audience_score"] = pd.to_numeric(
        df["audience_score"],
        errors="raise",
    )

    df["score_gap"] = (
        df["audience_score"]
        - df["critic_score"]
    )

    df["absolute_gap"] = (
        df["score_gap"]
        .abs()
    )

    df["_split_date"] = (
        split_date
    )

    train = df[
        df["_split_date"]
        <= train_end
    ].copy()

    validation = df[
        (
            df["_split_date"]
            > train_end
        )
        & (
            df["_split_date"]
            <= validation_end
        )
    ].copy()

    test = df[
        df["_split_date"]
        > validation_end
    ].copy()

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
        f"{len(test):,}"
    )

    if (
        len(train) != 9226
        or len(validation) != 2642
        or len(test) != 1312
    ):
        raise RuntimeError(
            "v0.1 split counts were not reproduced."
        )

    print(
        "  v0.1 split reproduction: PASS"
    )

    # =========================================================================
    # HARD TARGET-LEAKAGE CHECK
    # =========================================================================

    overlap = (
        set(
            TARGETS
        )
        & set(
            selected_features
        )
    )

    if overlap:
        raise RuntimeError(
            "TARGET LEAKAGE DETECTED: "
            + ", ".join(
                sorted(
                    overlap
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
    # VERIFY v0.1 VALIDATION RESULTS
    # =========================================================================

    v01_results = pd.read_csv(
        V01_RESULTS
    )

    expected_validation_mae = {}

    for target in TARGETS:

        x = (
            v01_results[
                v01_results[
                    "target"
                ]
                == target
            ]
            .sort_values(
                [
                    "validation_mae",
                    "validation_rmse",
                ]
            )
        )

        if x.empty:
            raise RuntimeError(
                f"No v0.1 results for {target}"
            )

        expected_validation_mae[
            target
        ] = float(
            x.iloc[0][
                "validation_mae"
            ]
        )

    # =========================================================================
    # DEFINE FROZEN FEATURE SETS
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
        if c in NEW_TIMING_FEATURES
    ]

    all_minus_timing = [
        c
        for c in selected_features
        if c not in new_timing
    ]

    all_minus_release_year = [
        c
        for c in selected_features
        if c != "release_year"
    ]

    all_minus_mpa = [
        c
        for c in selected_features
        if feature_family(
            c
        )
        != "mpa"
    ]

    all_minus_personnel_history = [
        c
        for c in selected_features
        if feature_family(
            c
        )
        != "personnel_history"
    ]

    all_minus_release_pattern = [
        c
        for c in selected_features
        if feature_family(
            c
        )
        != "release_pattern"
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
                all_minus_timing,
            ),
            (
                "all_minus_release_year",
                all_minus_release_year,
            ),
            (
                "all_minus_mpa",
                all_minus_mpa,
            ),
            (
                "all_minus_personnel_history",
                all_minus_personnel_history,
            ),
            (
                "all_minus_release_pattern",
                all_minus_release_pattern,
            ),
        ]
    )

    feature_set_manifest_rows = []

    for set_name, features in (
        FEATURE_SETS.items()
    ):

        for feature in features:

            feature_set_manifest_rows.append(
                {
                    "feature_set":
                        set_name,

                    "feature":
                        feature,

                    "feature_family":
                        feature_family(
                            feature
                        ),
                }
            )

    pd.DataFrame(
        feature_set_manifest_rows
    ).to_csv(
        OUTPUT_DIR
        / "rf_v02_feature_set_manifest.csv",
        index=False,
    )

    print()
    print("=" * 78)
    print(
        "FEATURE-SET DEFINITIONS"
    )
    print("=" * 78)

    for name, features in (
        FEATURE_SETS.items()
    ):

        print(
            f"{name:30s} "
            f"{len(features):3d} raw predictors"
        )

    # =========================================================================
    # ABLATION ANALYSIS
    #
    # Uses only train -> validation.
    # Frozen target-specific hyperparameters from v0.1.
    # =========================================================================

    ablation_rows = []

    full_models = {}
    full_preprocessors = {}
    full_validation_frames = {}

    print()
    print("=" * 78)
    print(
        "FIXED-SPECIFICATION VALIDATION ABLATION"
    )
    print("=" * 78)

    for target_index, target in enumerate(
        TARGETS
    ):

        print()
        print("-" * 78)
        print(
            f"TARGET: {target}"
        )
        print("-" * 78)

        cfg = selected_configs[
            target
        ]

        y_train = (
            train[
                target
            ]
            .astype(float)
        )

        y_validation = (
            validation[
                target
            ]
            .astype(float)
        )

        for set_index, (
            feature_set_name,
            feature_set,
        ) in enumerate(
            FEATURE_SETS.items()
        ):

            numeric = [
                c
                for c in feature_set
                if c
                in numeric_features_all
            ]

            categorical = [
                c
                for c in feature_set
                if c
                in categorical_features_all
            ]

            X_train = (
                train[
                    feature_set
                ]
                .copy()
            )

            X_validation = (
                validation[
                    feature_set
                ]
                .copy()
            )

            preprocessor = (
                make_preprocessor(
                    numeric,
                    categorical,
                )
            )

            X_train_t = (
                preprocessor
                .fit_transform(
                    X_train
                )
            )

            X_validation_t = (
                preprocessor
                .transform(
                    X_validation
                )
            )

            model = make_rf(
                cfg=cfg,
                n_estimators=n_estimators,
                random_state=random_state,
            )

            start = time.time()

            model.fit(
                X_train_t,
                y_train,
            )

            train_pred = model.predict(
                X_train_t
            )

            validation_pred = (
                model.predict(
                    X_validation_t
                )
            )

            train_metrics = (
                regression_metrics(
                    y_train,
                    train_pred,
                )
            )

            validation_metrics = (
                regression_metrics(
                    y_validation,
                    validation_pred,
                )
            )

            elapsed = (
                time.time()
                - start
            )

            ablation_rows.append(
                {
                    "target":
                        target,

                    "feature_set":
                        feature_set_name,

                    "raw_predictor_count":
                        len(
                            feature_set
                        ),

                    "transformed_predictor_count":
                        int(
                            X_train_t.shape[1]
                        ),

                    "train_mae":
                        train_metrics[
                            "mae"
                        ],

                    "validation_mae":
                        validation_metrics[
                            "mae"
                        ],

                    "validation_rmse":
                        validation_metrics[
                            "rmse"
                        ],

                    "validation_median_ae":
                        validation_metrics[
                            "median_ae"
                        ],

                    "validation_r2":
                        validation_metrics[
                            "r2"
                        ],

                    "generalization_gap_mae":
                        (
                            validation_metrics[
                                "mae"
                            ]
                            - train_metrics[
                                "mae"
                            ]
                        ),

                    "fit_seconds":
                        elapsed,
                }
            )

            print(
                f"{feature_set_name:30s} "
                f"MAE={validation_metrics['mae']:.5f} "
                f"R²={validation_metrics['r2']:.5f}"
            )

            if (
                feature_set_name
                == "all_enriched"
            ):

                expected = (
                    expected_validation_mae[
                        target
                    ]
                )

                difference = abs(
                    validation_metrics[
                        "mae"
                    ]
                    - expected
                )

                if difference > 1e-6:
                    raise RuntimeError(
                        f"v0.1 validation MAE was not "
                        f"reproduced for {target}. "
                        f"Expected {expected:.10f}, "
                        f"got "
                        f"{validation_metrics['mae']:.10f}"
                    )

                full_models[
                    target
                ] = model

                full_preprocessors[
                    target
                ] = preprocessor

                full_validation_frames[
                    target
                ] = X_validation

        print(
            "  v0.1 full-model reproduction: PASS"
        )

    ablations = pd.DataFrame(
        ablation_rows
    )

    # Relative to all-enriched performance.
    baseline_mae_map = (
        ablations[
            ablations[
                "feature_set"
            ]
            == "all_enriched"
        ]
        .set_index(
            "target"
        )[
            "validation_mae"
        ]
        .to_dict()
    )

    ablations[
        "mae_delta_vs_all_enriched"
    ] = ablations.apply(
        lambda row:
            row[
                "validation_mae"
            ]
            - baseline_mae_map[
                row[
                    "target"
                ]
            ],
        axis=1,
    )

    ablations.to_csv(
        OUTPUT_DIR
        / "rf_v02_ablation_results.csv",
        index=False,
    )

    # =========================================================================
    # PREDEFINED INCREMENTAL CONTRASTS
    # =========================================================================

    def get_mae(
        target,
        feature_set,
    ):
        x = ablations[
            (
                ablations[
                    "target"
                ]
                == target
            )
            & (
                ablations[
                    "feature_set"
                ]
                == feature_set
            )
        ]

        if len(x) != 1:
            raise RuntimeError(
                "Ablation lookup failure."
            )

        return float(
            x.iloc[0][
                "validation_mae"
            ]
        )

    contrast_rows = []

    for target in TARGETS:

        all_mae = get_mae(
            target,
            "all_enriched",
        )

        core_mae = get_mae(
            target,
            "core_like_only",
        )

        core_timing_mae = get_mae(
            target,
            "core_plus_us_timing",
        )

        comparisons = [
            (
                "us_timing_added_to_core",
                core_mae
                - core_timing_mae,
            ),
            (
                "us_timing_drop_from_all",
                get_mae(
                    target,
                    "all_minus_us_timing",
                )
                - all_mae,
            ),
            (
                "release_year_drop_from_all",
                get_mae(
                    target,
                    "all_minus_release_year",
                )
                - all_mae,
            ),
            (
                "mpa_drop_from_all",
                get_mae(
                    target,
                    "all_minus_mpa",
                )
                - all_mae,
            ),
            (
                "personnel_history_drop_from_all",
                get_mae(
                    target,
                    "all_minus_personnel_history",
                )
                - all_mae,
            ),
            (
                "release_pattern_drop_from_all",
                get_mae(
                    target,
                    "all_minus_release_pattern",
                )
                - all_mae,
            ),
            (
                "all_enrichment_vs_core_like",
                core_mae
                - all_mae,
            ),
        ]

        for contrast, improvement in comparisons:

            contrast_rows.append(
                {
                    "target":
                        target,

                    "contrast":
                        contrast,

                    # Positive means the added/retained information
                    # improved MAE.
                    "mae_improvement_points":
                        float(
                            improvement
                        ),
                }
            )

    contrasts = pd.DataFrame(
        contrast_rows
    )

    contrasts.to_csv(
        OUTPUT_DIR
        / "rf_v02_incremental_contrasts.csv",
        index=False,
    )

    # =========================================================================
    # BUILT-IN IMPURITY IMPORTANCE
    #
    # Development model only:
    # fitted on 70%, interpreted against 20% validation workflow.
    # =========================================================================

    impurity_rows = []

    for target in TARGETS:

        model = full_models[
            target
        ]

        preprocessor = (
            full_preprocessors[
                target
            ]
        )

        transformed = list(
            preprocessor
            .get_feature_names_out()
        )

        for transformed_feature, importance in zip(
            transformed,
            model.feature_importances_,
        ):

            raw = (
                raw_feature_from_transformed(
                    transformed_feature,
                    numeric_features_all,
                    categorical_features_all,
                )
            )

            impurity_rows.append(
                {
                    "target":
                        target,

                    "transformed_feature":
                        transformed_feature,

                    "raw_feature":
                        raw,

                    "feature_family":
                        feature_family(
                            raw
                        ),

                    "impurity_importance":
                        float(
                            importance
                        ),
                }
            )

    impurity = pd.DataFrame(
        impurity_rows
    )

    impurity.to_csv(
        OUTPUT_DIR
        / "rf_v02_impurity_importance_transformed.csv",
        index=False,
    )

    impurity_family = (
        impurity
        .groupby(
            [
                "target",
                "feature_family",
            ],
            as_index=False,
        )[
            "impurity_importance"
        ]
        .sum()
    )

    impurity_family.to_csv(
        OUTPUT_DIR
        / "rf_v02_impurity_importance_families.csv",
        index=False,
    )

    # =========================================================================
    # HELD-OUT VALIDATION PERMUTATION IMPORTANCE
    #
    # IMPORTANT:
    # Uses validation only.
    # The final 10% test is not touched.
    # =========================================================================

    raw_perm_frames = []
    family_perm_frames = []

    print()
    print("=" * 78)
    print(
        "VALIDATION PERMUTATION IMPORTANCE"
    )
    print("=" * 78)

    for target_index, target in enumerate(
        TARGETS
    ):

        print()
        print(
            f"Permutation importance: "
            f"{target}"
        )

        y_validation = (
            validation[
                target
            ]
            .astype(float)
        )

        X_validation = (
            validation[
                selected_features
            ]
            .copy()
        )

        model = full_models[
            target
        ]

        preprocessor = (
            full_preprocessors[
                target
            ]
        )

        raw_perm = (
            raw_permutation_importance(
                target=target,
                X_validation=X_validation,
                y_validation=y_validation,
                preprocessor=preprocessor,
                model=model,
                selected_features=selected_features,
                repeats=PERMUTATION_REPEATS,
                seed=(
                    random_state
                    + target_index
                    * 1000000
                ),
            )
        )

        raw_perm_frames.append(
            raw_perm
        )

        family_perm = (
            grouped_permutation_importance(
                target=target,
                X_validation=X_validation,
                y_validation=y_validation,
                preprocessor=preprocessor,
                model=model,
                selected_features=selected_features,
                repeats=PERMUTATION_REPEATS,
                seed=(
                    random_state
                    + target_index
                    * 1000000
                ),
            )
        )

        family_perm_frames.append(
            family_perm
        )

        print(
            family_perm
            .sort_values(
                "mean_mae_increase",
                ascending=False,
            )
            [
                [
                    "feature_family",
                    "mean_mae_increase",
                    "std_mae_increase",
                ]
            ]
            .head(10)
            .to_string(
                index=False
            )
        )

    raw_permutation = (
        pd.concat(
            raw_perm_frames,
            ignore_index=True,
        )
    )

    raw_permutation[
        "importance_rank_within_target"
    ] = (
        raw_permutation
        .groupby(
            "target"
        )[
            "mean_mae_increase"
        ]
        .rank(
            method="dense",
            ascending=False,
        )
    )

    raw_permutation.to_csv(
        OUTPUT_DIR
        / "rf_v02_permutation_importance_raw_features.csv",
        index=False,
    )

    family_permutation = (
        pd.concat(
            family_perm_frames,
            ignore_index=True,
        )
    )

    family_permutation[
        "importance_rank_within_target"
    ] = (
        family_permutation
        .groupby(
            "target"
        )[
            "mean_mae_increase"
        ]
        .rank(
            method="dense",
            ascending=False,
        )
    )

    family_permutation.to_csv(
        OUTPUT_DIR
        / "rf_v02_permutation_importance_families.csv",
        index=False,
    )

    # =========================================================================
    # RELEASE-YEAR ROBUSTNESS TABLE
    # =========================================================================

    release_year_rows = []

    for target in TARGETS:

        with_year = ablations[
            (
                ablations[
                    "target"
                ]
                == target
            )
            & (
                ablations[
                    "feature_set"
                ]
                == "all_enriched"
            )
        ].iloc[0]

        without_year = ablations[
            (
                ablations[
                    "target"
                ]
                == target
            )
            & (
                ablations[
                    "feature_set"
                ]
                == "all_minus_release_year"
            )
        ].iloc[0]

        release_year_rows.append(
            {
                "target":
                    target,

                "validation_mae_with_release_year":
                    float(
                        with_year[
                            "validation_mae"
                        ]
                    ),

                "validation_mae_without_release_year":
                    float(
                        without_year[
                            "validation_mae"
                        ]
                    ),

                "mae_cost_of_removing_release_year":
                    float(
                        without_year[
                            "validation_mae"
                        ]
                        - with_year[
                            "validation_mae"
                        ]
                    ),

                "validation_r2_with_release_year":
                    float(
                        with_year[
                            "validation_r2"
                        ]
                    ),

                "validation_r2_without_release_year":
                    float(
                        without_year[
                            "validation_r2"
                        ]
                    ),
            }
        )

    release_year_robustness = (
        pd.DataFrame(
            release_year_rows
        )
    )

    release_year_robustness.to_csv(
        OUTPUT_DIR
        / "rf_v02_release_year_robustness.csv",
        index=False,
    )

    # =========================================================================
    # NEW SEASONALITY SUMMARY
    # =========================================================================

    timing_summary_rows = []

    for target in TARGETS:

        core = get_mae(
            target,
            "core_like_only",
        )

        core_plus = get_mae(
            target,
            "core_plus_us_timing",
        )

        all_full = get_mae(
            target,
            "all_enriched",
        )

        all_without = get_mae(
            target,
            "all_minus_us_timing",
        )

        perm = family_permutation[
            (
                family_permutation[
                    "target"
                ]
                == target
            )
            & (
                family_permutation[
                    "feature_family"
                ]
                == "us_theatrical_seasonality"
            )
        ]

        if len(perm) == 1:
            perm_mean = float(
                perm.iloc[0][
                    "mean_mae_increase"
                ]
            )

            perm_std = float(
                perm.iloc[0][
                    "std_mae_increase"
                ]
            )
        else:
            perm_mean = np.nan
            perm_std = np.nan

        timing_summary_rows.append(
            {
                "target":
                    target,

                "core_mae":
                    core,

                "core_plus_timing_mae":
                    core_plus,

                "timing_improvement_when_added_to_core":
                    core
                    - core_plus,

                "all_enriched_mae":
                    all_full,

                "all_minus_timing_mae":
                    all_without,

                "timing_improvement_within_full_model":
                    all_without
                    - all_full,

                "group_permutation_mae_increase":
                    perm_mean,

                "group_permutation_std":
                    perm_std,
            }
        )

    timing_summary = pd.DataFrame(
        timing_summary_rows
    )

    timing_summary.to_csv(
        OUTPUT_DIR
        / "rf_v02_us_timing_summary.csv",
        index=False,
    )

    # =========================================================================
    # SUMMARY JSON
    # =========================================================================

    summary = {
        "version":
            "rf_four_targets_70_20_10_v0.2",

        "phase_type":
            "fixed_specification_interpretability_and_ablation",

        "input":
            str(INPUT),

        "input_sha256":
            sha256_file(
                INPUT
            ),

        "v01_artifact":
            str(V01_ARTIFACT),

        "v01_artifact_sha256":
            sha256_file(
                V01_ARTIFACT
            ),

        "train_rows":
            int(
                len(train)
            ),

        "validation_rows":
            int(
                len(validation)
            ),

        "test_rows_untouched":
            int(
                len(test)
            ),

        "test_predictions_generated":
            False,

        "test_metrics_generated":
            False,

        "new_hyperparameter_search":
            False,

        "permutation_repeats":
            PERMUTATION_REPEATS,

        "targets":
            TARGETS,

        "feature_sets": {
            name: features
            for name, features
            in FEATURE_SETS.items()
        },

        "selected_configs_reused_from_v01": {
            target:
                selected_configs[
                    target
                ]["name"]
            for target in TARGETS
        },

        "timing_summary":
            timing_summary.to_dict(
                orient="records"
            ),

        "release_year_robustness":
            release_year_robustness.to_dict(
                orient="records"
            ),
    }

    (
        OUTPUT_DIR
        / "rf_v02_summary.json"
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
        "PASS — RANDOM FOREST v0.2 COMPLETE"
    )
    print("=" * 78)

    print()
    print(
        "v0.1 split reproduced: YES"
    )

    print(
        "v0.1 selected hyperparameters reused: YES"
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
        "U.S. THEATRICAL TIMING RESULTS"
    )

    print(
        timing_summary.to_string(
            index=False
        )
    )

    print()
    print(
        "RELEASE-YEAR ROBUSTNESS"
    )

    print(
        release_year_robustness.to_string(
            index=False
        )
    )

    print()
    print(
        "ABLATION CONTRASTS"
    )

    print(
        contrasts
        .pivot(
            index="target",
            columns="contrast",
            values="mae_improvement_points",
        )
        .round(6)
        .to_string()
    )

    print()
    print(
        "Interpretation of ablation contrasts:"
    )

    print(
        "  positive value = retained/added feature information improved validation MAE"
    )

    print(
        "  negative value = validation MAE improved when that information was absent"
    )

    print()
    print(
        f"Reports:\n  "
        f"{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
