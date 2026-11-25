from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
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

REPORT_DIR = (
    ROOT
    / "reports/rf_four_targets_70_20_10_v01"
)

MODEL_PATH = (
    REPORT_DIR
    / "rf_four_targets_70_20_10_v01.joblib"
)

RANDOM_STATE = 163
N_ESTIMATORS = 600

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.20
TEST_FRACTION = 0.10

EXPECTED_ROWS = 13180

TARGETS = [
    "critic_score",
    "audience_score",
    "score_gap",
    "absolute_gap",
]


# =============================================================================
# APPROVED PREDICTOR FAMILIES
# =============================================================================

GENRE_FEATURES = [
    "genre_action",
    "genre_adventure",
    "genre_animation",
    "genre_anime",
    "genre_biography",
    "genre_comedy",
    "genre_crime",
    "genre_documentary",
    "genre_drama",
    "genre_fantasy",
    "genre_history",
    "genre_holiday",
    "genre_horror",
    "genre_kids_family",
    "genre_lgbtq",
    "genre_music",
    "genre_musical",
    "genre_mystery_thriller",
    "genre_romance",
    "genre_sci_fi",
    "genre_sports",
    "genre_sports_fitness",
    "genre_war",
    "genre_western",
]

BASE_NUMERIC = [
    # Canonical historical chronology
    "release_year",

    # Basic film attributes
    "runtime_minutes",
    "genre_count",

    # Language indicators
    "language_english",
    "language_missing",

    # Personnel counts
    "director_count",
    "writer_count",
    "principal_cast_count",
]

RATING_CONTENT_FEATURES = [
    "rating_contents_count",
    "rating_content_violence",
    "rating_content_language",
    "rating_content_sexual",
    "rating_content_nudity",
    "rating_content_substance",
    "rating_content_frightening",
    "rating_content_thematic",
    "rating_content_peril",
]

PERSONNEL_HISTORY_FEATURES = [
    "director_prior_corpus_films_mean",
    "director_prior_corpus_films_max",
    "director_share_with_prior_corpus_film",
    "director_age_mean_years",
    "director_age_known_share",

    "writer_prior_corpus_films_mean",
    "writer_prior_corpus_films_max",
    "writer_share_with_prior_corpus_film",
    "writer_age_mean_years",
    "writer_age_known_share",

    "principal_cast_prior_corpus_films_mean",
    "principal_cast_prior_corpus_films_max",
    "principal_cast_share_with_prior_corpus_film",
    "principal_cast_age_mean_years",
    "principal_cast_age_known_share",
]

# v0.5.1 enriched timing features
NEW_TIMING_FEATURES = [
    "us_theatrical_release_day_of_year_sin",
    "us_theatrical_release_day_of_year_cos",
]

CATEGORICAL_FEATURES_CANDIDATES = [
    "mpa_rating_group",
    "tmdb_release_pattern",
    "language_base",
]


# =============================================================================
# PREDECLARED RANDOM FOREST CANDIDATES
#
# These are fixed before seeing validation/test performance.
# =============================================================================

RF_CONFIGS = [
    {
        "name": "rf_d08_leaf10_sqrt",
        "max_depth": 8,
        "min_samples_leaf": 10,
        "max_features": "sqrt",
        "max_samples": None,
    },
    {
        "name": "rf_d12_leaf05_sqrt",
        "max_depth": 12,
        "min_samples_leaf": 5,
        "max_features": "sqrt",
        "max_samples": None,
    },
    {
        "name": "rf_d12_leaf05_half",
        "max_depth": 12,
        "min_samples_leaf": 5,
        "max_features": 0.5,
        "max_samples": None,
    },
    {
        "name": "rf_d16_leaf03_half",
        "max_depth": 16,
        "min_samples_leaf": 3,
        "max_features": 0.5,
        "max_samples": None,
    },
    {
        "name": "rf_d20_leaf02_half",
        "max_depth": 20,
        "min_samples_leaf": 2,
        "max_features": 0.5,
        "max_samples": None,
    },
    {
        "name": "rf_unlimited_leaf05_half",
        "max_depth": None,
        "min_samples_leaf": 5,
        "max_features": 0.5,
        "max_samples": None,
    },
    {
        "name": "rf_d16_leaf05_70pct_sample80",
        "max_depth": 16,
        "min_samples_leaf": 5,
        "max_features": 0.7,
        "max_samples": 0.8,
    },
    {
        "name": "rf_unlimited_leaf03_sqrt_sample80",
        "max_depth": None,
        "min_samples_leaf": 3,
        "max_features": "sqrt",
        "max_samples": 0.8,
    },
]


# =============================================================================
# HELPERS
# =============================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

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
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
        ]
    )

    categorical = Pipeline(
        steps=[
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
        transformers=[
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


def nearest_cumulative_date(
    cumulative_counts,
    desired_count,
    minimum_date=None,
):
    x = cumulative_counts.copy()

    if minimum_date is not None:
        x = x[
            x.index > minimum_date
        ]

    if x.empty:
        raise RuntimeError(
            "No valid chronological split boundary."
        )

    distance = (
        x
        - desired_count
    ).abs()

    return distance.idxmin()


def build_temporal_split(df):
    """
    Build approximately 70/20/10 chronological blocks.

    All films sharing the same canonical theatrical date remain
    in the same partition.
    """

    date_candidates = [
        "release_date_theaters",
        "rt_release_date_theaters_anchor",
    ]

    date_col = next(
        (
            c
            for c in date_candidates
            if c in df.columns
        ),
        None,
    )

    if date_col is None:
        raise RuntimeError(
            "No exact canonical theatrical-date column found."
        )

    dates = pd.to_datetime(
        df[date_col],
        errors="raise",
    ).dt.normalize()

    if dates.isna().any():
        raise RuntimeError(
            "Canonical release date contains missing values."
        )

    df = df.copy()

    df["_split_date"] = dates

    counts = (
        df.groupby(
            "_split_date",
            observed=True,
        )
        .size()
        .sort_index()
    )

    cumulative = counts.cumsum()

    n = len(df)

    desired_train = (
        n * TRAIN_FRACTION
    )

    desired_train_val = (
        n
        * (
            TRAIN_FRACTION
            + VALIDATION_FRACTION
        )
    )

    train_end_date = nearest_cumulative_date(
        cumulative,
        desired_train,
    )

    validation_end_date = nearest_cumulative_date(
        cumulative,
        desired_train_val,
        minimum_date=train_end_date,
    )

    df["split"] = np.select(
        [
            df["_split_date"]
            <= train_end_date,

            (
                (
                    df["_split_date"]
                    > train_end_date
                )
                & (
                    df["_split_date"]
                    <= validation_end_date
                )
            ),
        ],
        [
            "train",
            "validation",
        ],
        default="test",
    )

    return (
        df,
        date_col,
        train_end_date,
        validation_end_date,
    )


def feature_family(name):
    x = str(name)

    if x.startswith("num__"):
        x = x[5:]

    if x.startswith("cat__"):
        x = x[5:]

    if x in NEW_TIMING_FEATURES:
        return "us_theatrical_seasonality"

    if x.startswith("genre_"):
        return "genre"

    if x.startswith("rating_content"):
        return "rating_content"

    if x.startswith("director_"):
        return "director"

    if x.startswith("writer_"):
        return "writer"

    if x.startswith("principal_cast_"):
        return "principal_cast"

    if x.startswith("mpa_rating_group"):
        return "mpa_rating_group"

    if x.startswith("tmdb_release_pattern"):
        return "release_pattern"

    if x.startswith("language_"):
        return "language"

    if x.startswith("runtime"):
        return "runtime"

    if x == "release_year":
        return "release_year"

    return x


# =============================================================================
# MAIN
# =============================================================================

def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print(
        "DMC RANDOM FOREST — FOUR TARGETS — 70/20/10 v0.1"
    )
    print("=" * 78)

    print(
        f"Input : {INPUT}"
    )

    print(
        f"Output: {REPORT_DIR}"
    )

    print()

    if not INPUT.exists():
        raise FileNotFoundError(
            INPUT
        )

    # =========================================================================
    # LOAD DATA
    # =========================================================================

    df = pd.read_parquet(
        INPUT
    ).copy()

    if len(df) != EXPECTED_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_ROWS:,} rows; "
            f"found {len(df):,}."
        )

    print(
        f"Rows loaded: {len(df):,}"
    )

    required_base = [
        "critic_score",
        "audience_score",
        "release_year",
    ]

    missing = [
        c
        for c in required_base
        if c not in df.columns
    ]

    if missing:
        raise KeyError(
            "Missing required columns: "
            + ", ".join(missing)
        )

    # =========================================================================
    # DEFINE AND VERIFY FOUR TARGETS
    # =========================================================================

    df["critic_score"] = pd.to_numeric(
        df["critic_score"],
        errors="raise",
    )

    df["audience_score"] = pd.to_numeric(
        df["audience_score"],
        errors="raise",
    )

    computed_gap = (
        df["audience_score"]
        - df["critic_score"]
    )

    if "score_gap" in df.columns:

        old_gap = pd.to_numeric(
            df["score_gap"],
            errors="coerce",
        )

        valid = old_gap.notna()

        if not np.allclose(
            old_gap.loc[valid],
            computed_gap.loc[valid],
            atol=1e-10,
            rtol=0,
        ):
            raise RuntimeError(
                "Existing score_gap does not match "
                "audience_score - critic_score."
            )

    df["score_gap"] = computed_gap

    computed_absolute_gap = (
        df["score_gap"].abs()
    )

    if "absolute_gap" in df.columns:

        old_abs = pd.to_numeric(
            df["absolute_gap"],
            errors="coerce",
        )

        valid = old_abs.notna()

        if not np.allclose(
            old_abs.loc[valid],
            computed_absolute_gap.loc[valid],
            atol=1e-10,
            rtol=0,
        ):
            raise RuntimeError(
                "Existing absolute_gap does not equal "
                "abs(score_gap)."
            )

    df["absolute_gap"] = (
        computed_absolute_gap
    )

    for target in TARGETS:

        if df[target].isna().any():
            raise RuntimeError(
                f"Target {target} contains missing values."
            )

    print()
    print("TARGETS")
    print(
        "  critic_score"
    )
    print(
        "  audience_score"
    )
    print(
        "  score_gap = audience_score - critic_score"
    )
    print(
        "  absolute_gap = abs(score_gap)"
    )

    # =========================================================================
    # TARGET-BLIND CHRONOLOGICAL 70/20/10 SPLIT
    # =========================================================================

    (
        df,
        split_date_col,
        train_end,
        validation_end,
    ) = build_temporal_split(
        df
    )

    split_counts = (
        df["split"]
        .value_counts()
        .reindex(
            [
                "train",
                "validation",
                "test",
            ]
        )
    )

    split_pct = (
        split_counts
        / len(df)
        * 100.0
    )

    print()
    print("=" * 78)
    print(
        "FROZEN CHRONOLOGICAL SPLIT"
    )
    print("=" * 78)

    print(
        f"Canonical date column: "
        f"{split_date_col}"
    )

    print(
        f"Training ends: "
        f"{train_end.date()}"
    )

    print(
        f"Validation ends: "
        f"{validation_end.date()}"
    )

    print()

    for name in [
        "train",
        "validation",
        "test",
    ]:

        print(
            f"{name:10s}: "
            f"{int(split_counts[name]):,} "
            f"({split_pct[name]:.3f}%)"
        )

    # =========================================================================
    # SAVE SPLIT MANIFEST BEFORE MODELING
    # =========================================================================

    manifest_cols = [
        c
        for c in [
            "film_id",
            "imdb_id",
            "title",
            split_date_col,
            "release_year",
        ]
        if c in df.columns
    ]

    split_manifest = (
        df[
            manifest_cols
            + ["split"]
        ]
        .copy()
        .sort_values(
            [
                split_date_col,
                "imdb_id"
                if "imdb_id" in df.columns
                else split_date_col,
            ],
            kind="stable",
        )
    )

    split_manifest_path = (
        REPORT_DIR
        / "rf_v01_split_manifest.csv"
    )

    split_manifest.to_csv(
        split_manifest_path,
        index=False,
    )

    # =========================================================================
    # PREDICTOR WHITELIST
    # =========================================================================

    numeric_candidates = (
        BASE_NUMERIC
        + GENRE_FEATURES
        + RATING_CONTENT_FEATURES
        + PERSONNEL_HISTORY_FEATURES
        + NEW_TIMING_FEATURES
    )

    # Preserve already-engineered cyclic release variables when available.
    existing_cyclic = [
        c
        for c in df.columns
        if (
            (
                "release" in c.lower()
                or "month" in c.lower()
                or "day_of_week" in c.lower()
            )
            and (
                c.lower().endswith("_sin")
                or c.lower().endswith("_cos")
            )
        )
    ]

    for c in existing_cyclic:

        if c not in numeric_candidates:
            numeric_candidates.append(
                c
            )

    numeric_features = [
        c
        for c in numeric_candidates
        if c in df.columns
    ]

    categorical_features = [
        c
        for c in CATEGORICAL_FEATURES_CANDIDATES
        if c in df.columns
    ]

    # =========================================================================
    # HARD LEAKAGE GUARD
    # =========================================================================

    selected_features = (
        numeric_features
        + categorical_features
    )

    direct_target_columns = set(
        TARGETS
    )

    overlap = (
        direct_target_columns
        & set(
            selected_features
        )
    )

    if overlap:
        raise RuntimeError(
            "FATAL TARGET LEAKAGE: "
            + ", ".join(
                sorted(overlap)
            )
        )

    # Extra semantic guard.
    forbidden_predictor_tokens = [
        "critic_score",
        "audience_score",
        "score_gap",
        "absolute_gap",
        "tomatometer",
        "audience_rating",
    ]

    bad = [
        c
        for c in selected_features
        if any(
            token in c.lower()
            for token
            in forbidden_predictor_tokens
        )
    ]

    if bad:
        raise RuntimeError(
            "Potential target-derived predictor detected: "
            + ", ".join(
                bad
            )
        )

    # Do not use the alternate U.S. release year as chronology.
    if (
        "us_theatrical_release_year"
        in selected_features
    ):
        raise RuntimeError(
            "us_theatrical_release_year "
            "must not enter the predictor matrix."
        )

    # Never use provenance/QC variables as predictors.
    prohibited_provenance = {
        "us_theatrical_release_basis",
        "us_theatrical_tmdb_type",
        "us_theatrical_date_offset_days_from_rt",
        "tmdb_post_snapshot_record_count",
        "tmdb_distant_pre_snapshot_record_count",
    }

    provenance_overlap = (
        prohibited_provenance
        & set(
            selected_features
        )
    )

    if provenance_overlap:
        raise RuntimeError(
            "Provenance variables entered predictor set: "
            + ", ".join(
                sorted(
                    provenance_overlap
                )
            )
        )

    # =========================================================================
    # NORMALIZE PREDICTOR TYPES
    # =========================================================================

    for c in numeric_features:

        df[c] = pd.to_numeric(
            df[c],
            errors="coerce",
        )

    for c in categorical_features:

        df[c] = (
            df[c]
            .astype("object")
            .where(
                df[c].notna(),
                np.nan,
            )
        )

    train = (
        df[
            df["split"]
            == "train"
        ]
        .copy()
    )

    val = (
        df[
            df["split"]
            == "validation"
        ]
        .copy()
    )

    test = (
        df[
            df["split"]
            == "test"
        ]
        .copy()
    )

    # Remove numeric columns that are entirely missing in training.
    numeric_features = [
        c
        for c in numeric_features
        if train[c].notna().any()
    ]

    categorical_features = [
        c
        for c in categorical_features
        if train[c].notna().any()
    ]

    selected_features = (
        numeric_features
        + categorical_features
    )

    print()
    print("=" * 78)
    print(
        "PREDICTOR MATRIX"
    )
    print("=" * 78)

    print(
        f"Numeric columns     : "
        f"{len(numeric_features)}"
    )

    print(
        f"Categorical columns : "
        f"{len(categorical_features)}"
    )

    print(
        f"Raw predictors      : "
        f"{len(selected_features)}"
    )

    print()
    print(
        "Target columns in X: 0"
    )

    predictor_manifest = pd.DataFrame(
        {
            "feature":
                selected_features,

            "type": [
                (
                    "numeric"
                    if c in numeric_features
                    else "categorical"
                )
                for c in selected_features
            ],
        }
    )

    predictor_manifest.to_csv(
        REPORT_DIR
        / "rf_v01_predictor_manifest.csv",
        index=False,
    )

    # =========================================================================
    # DEVELOPMENT PREPROCESSING:
    # FIT ON TRAINING SET ONLY
    # =========================================================================

    X_train = train[
        selected_features
    ].copy()

    X_val = val[
        selected_features
    ].copy()

    dev_preprocessor = make_preprocessor(
        numeric_features,
        categorical_features,
    )

    X_train_t = (
        dev_preprocessor
        .fit_transform(
            X_train
        )
    )

    X_val_t = (
        dev_preprocessor
        .transform(
            X_val
        )
    )

    transformed_names = list(
        dev_preprocessor
        .get_feature_names_out()
    )

    print(
        f"Transformed predictors: "
        f"{len(transformed_names):,}"
    )

    # =========================================================================
    # FOUR TARGET-SPECIFIC RANDOM FOREST SEARCHES
    # =========================================================================

    candidate_rows = []
    selected_configs = {}
    validation_predictions = {}

    print()
    print("=" * 78)
    print(
        "VALIDATION-STAGE RANDOM FOREST SEARCH"
    )
    print("=" * 78)

    for target in TARGETS:

        print()
        print("-" * 78)
        print(
            f"TARGET: {target}"
        )
        print("-" * 78)

        y_train = (
            train[target]
            .astype(float)
        )

        y_val = (
            val[target]
            .astype(float)
        )

        # ---------------------------------------------------------------------
        # Dummy comparator
        # ---------------------------------------------------------------------

        dummy = DummyRegressor(
            strategy="median"
        )

        dummy.fit(
            np.zeros(
                (len(y_train), 1)
            ),
            y_train,
        )

        dummy_val_pred = (
            dummy.predict(
                np.zeros(
                    (len(y_val), 1)
                )
            )
        )

        dummy_metrics = metrics(
            y_val,
            dummy_val_pred,
        )

        print(
            f"Median dummy validation MAE: "
            f"{dummy_metrics['mae']:.6f}"
        )

        target_candidates = []

        # ---------------------------------------------------------------------
        # Candidate RFs
        # ---------------------------------------------------------------------

        for i, cfg in enumerate(
            RF_CONFIGS,
            start=1,
        ):

            start = time.time()

            model = RandomForestRegressor(
                n_estimators=N_ESTIMATORS,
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
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )

            model.fit(
                X_train_t,
                y_train,
            )

            train_pred = (
                model.predict(
                    X_train_t
                )
            )

            val_pred = (
                model.predict(
                    X_val_t
                )
            )

            train_m = metrics(
                y_train,
                train_pred,
            )

            val_m = metrics(
                y_val,
                val_pred,
            )

            elapsed = (
                time.time()
                - start
            )

            row = {
                "target":
                    target,

                "config":
                    cfg["name"],

                "n_estimators":
                    N_ESTIMATORS,

                "max_depth":
                    (
                        "None"
                        if cfg[
                            "max_depth"
                        ] is None
                        else cfg[
                            "max_depth"
                        ]
                    ),

                "min_samples_leaf":
                    cfg[
                        "min_samples_leaf"
                    ],

                "max_features":
                    cfg[
                        "max_features"
                    ],

                "max_samples":
                    (
                        "None"
                        if cfg[
                            "max_samples"
                        ] is None
                        else cfg[
                            "max_samples"
                        ]
                    ),

                "train_mae":
                    train_m["mae"],

                "validation_mae":
                    val_m["mae"],

                "validation_rmse":
                    val_m["rmse"],

                "validation_median_ae":
                    val_m["median_ae"],

                "validation_r2":
                    val_m["r2"],

                "mae_generalization_gap":
                    (
                        val_m["mae"]
                        - train_m["mae"]
                    ),

                "dummy_validation_mae":
                    dummy_metrics["mae"],

                "mae_improvement_vs_dummy":
                    (
                        dummy_metrics["mae"]
                        - val_m["mae"]
                    ),

                "fit_seconds":
                    elapsed,
            }

            candidate_rows.append(
                row
            )

            target_candidates.append(
                (
                    val_m["mae"],
                    val_m["rmse"],
                    cfg,
                    model,
                    val_pred,
                )
            )

            print(
                f"[{i}/{len(RF_CONFIGS)}] "
                f"{cfg['name']}: "
                f"val MAE={val_m['mae']:.5f}, "
                f"RMSE={val_m['rmse']:.5f}, "
                f"R²={val_m['r2']:.5f}"
            )

        # Select by MAE; RMSE breaks exact ties.
        target_candidates.sort(
            key=lambda z: (
                z[0],
                z[1],
            )
        )

        (
            best_mae,
            best_rmse,
            best_cfg,
            best_dev_model,
            best_val_pred,
        ) = target_candidates[0]

        selected_configs[
            target
        ] = best_cfg

        validation_predictions[
            target
        ] = best_val_pred

        print()
        print(
            f"SELECTED FOR {target}: "
            f"{best_cfg['name']}"
        )

        print(
            f"Validation MAE: "
            f"{best_mae:.6f}"
        )

    # =========================================================================
    # SAVE ALL DEVELOPMENT RESULTS
    # =========================================================================

    candidate_results = (
        pd.DataFrame(
            candidate_rows
        )
        .sort_values(
            [
                "target",
                "validation_mae",
                "validation_rmse",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    candidate_results.to_csv(
        REPORT_DIR
        / "rf_v01_validation_candidate_results.csv",
        index=False,
    )

    # =========================================================================
    # VALIDATION PREDICTION AUDIT
    # =========================================================================

    id_cols = [
        c
        for c in [
            "film_id",
            "imdb_id",
            "title",
            split_date_col,
            "release_year",
        ]
        if c in val.columns
    ]

    val_predictions = (
        val[id_cols]
        .copy()
        .reset_index(
            drop=True
        )
    )

    for target in TARGETS:

        actual = (
            val[target]
            .reset_index(
                drop=True
            )
        )

        pred = validation_predictions[
            target
        ]

        val_predictions[
            f"{target}_actual"
        ] = actual

        val_predictions[
            f"{target}_predicted"
        ] = pred

    # Coherence diagnostics:
    # what gap would the separately predicted critic/audience scores imply?
    val_predictions[
        "derived_gap_from_score_predictions"
    ] = (
        val_predictions[
            "audience_score_predicted"
        ]
        - val_predictions[
            "critic_score_predicted"
        ]
    )

    val_predictions[
        "derived_absolute_gap_from_score_predictions"
    ] = (
        val_predictions[
            "derived_gap_from_score_predictions"
        ]
        .abs()
    )

    val_predictions[
        "direct_vs_derived_gap_prediction_difference"
    ] = (
        val_predictions[
            "score_gap_predicted"
        ]
        - val_predictions[
            "derived_gap_from_score_predictions"
        ]
    )

    val_predictions.to_csv(
        REPORT_DIR
        / "rf_v01_validation_predictions.csv",
        index=False,
    )

    # =========================================================================
    # FREEZE CONFIGS, REFIT PREPROCESSOR ON TRAIN + VALIDATION
    #
    # Nothing from the test period has been used for feature fitting,
    # imputation, category discovery, or model selection.
    # =========================================================================

    development = (
        pd.concat(
            [
                train,
                val,
            ],
            axis=0,
        )
        .sort_values(
            "_split_date",
            kind="stable",
        )
        .copy()
    )

    X_development = development[
        selected_features
    ].copy()

    X_test = test[
        selected_features
    ].copy()

    final_preprocessor = make_preprocessor(
        numeric_features,
        categorical_features,
    )

    X_dev_t = (
        final_preprocessor
        .fit_transform(
            X_development
        )
    )

    X_test_t = (
        final_preprocessor
        .transform(
            X_test
        )
    )

    final_feature_names = list(
        final_preprocessor
        .get_feature_names_out()
    )

    # =========================================================================
    # FINAL ONE-TIME TEST EVALUATION
    # =========================================================================

    final_models = {}
    final_rows = {}

    test_predictions = (
        test[id_cols]
        .copy()
        .reset_index(
            drop=True
        )
    )

    print()
    print("=" * 78)
    print(
        "FINAL 10% TEMPORAL TEST — ONE-TIME EVALUATION"
    )
    print("=" * 78)

    for target in TARGETS:

        cfg = selected_configs[
            target
        ]

        model = RandomForestRegressor(
            n_estimators=N_ESTIMATORS,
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
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        y_dev = (
            development[
                target
            ]
            .astype(float)
        )

        y_test = (
            test[
                target
            ]
            .astype(float)
        )

        model.fit(
            X_dev_t,
            y_dev,
        )

        test_pred = (
            model.predict(
                X_test_t
            )
        )

        m = metrics(
            y_test,
            test_pred,
        )

        final_models[
            target
        ] = model

        final_rows[
            target
        ] = {
            "target":
                target,

            "selected_config":
                cfg["name"],

            "test_mae":
                m["mae"],

            "test_rmse":
                m["rmse"],

            "test_median_ae":
                m["median_ae"],

            "test_r2":
                m["r2"],
        }

        test_predictions[
            f"{target}_actual"
        ] = (
            y_test
            .reset_index(
                drop=True
            )
        )

        test_predictions[
            f"{target}_predicted"
        ] = test_pred

        # ---------------------------------------------------------------------
        # Feature importance for this target
        # ---------------------------------------------------------------------

        importance = pd.DataFrame(
            {
                "feature":
                    final_feature_names,

                "importance":
                    model.feature_importances_,
            }
        )

        importance[
            "feature_family"
        ] = (
            importance[
                "feature"
            ]
            .map(
                feature_family
            )
        )

        importance = (
            importance
            .sort_values(
                "importance",
                ascending=False,
            )
            .reset_index(
                drop=True
            )
        )

        importance.to_csv(
            REPORT_DIR
            / (
                f"rf_v01_feature_importance_"
                f"{target}.csv"
            ),
            index=False,
        )

        family_importance = (
            importance
            .groupby(
                "feature_family",
                as_index=False,
            )[
                "importance"
            ]
            .sum()
            .sort_values(
                "importance",
                ascending=False,
            )
        )

        family_importance.to_csv(
            REPORT_DIR
            / (
                f"rf_v01_feature_family_importance_"
                f"{target}.csv"
            ),
            index=False,
        )

        print()
        print(
            f"{target}"
        )

        print(
            f"  Selected: "
            f"{cfg['name']}"
        )

        print(
            f"  Test MAE: "
            f"{m['mae']:.6f}"
        )

        print(
            f"  Test RMSE: "
            f"{m['rmse']:.6f}"
        )

        print(
            f"  Test R²: "
            f"{m['r2']:.6f}"
        )

    # =========================================================================
    # PREDECLARED COHERENCE / DERIVED-TARGET COMPARISON
    # =========================================================================

    test_predictions[
        "derived_gap_from_score_predictions"
    ] = (
        test_predictions[
            "audience_score_predicted"
        ]
        - test_predictions[
            "critic_score_predicted"
        ]
    )

    test_predictions[
        "derived_absolute_gap_from_score_predictions"
    ] = (
        test_predictions[
            "derived_gap_from_score_predictions"
        ]
        .abs()
    )

    test_predictions[
        "direct_vs_derived_gap_prediction_difference"
    ] = (
        test_predictions[
            "score_gap_predicted"
        ]
        - test_predictions[
            "derived_gap_from_score_predictions"
        ]
    )

    direct_gap_metrics = metrics(
        test_predictions[
            "score_gap_actual"
        ],
        test_predictions[
            "score_gap_predicted"
        ],
    )

    derived_gap_metrics = metrics(
        test_predictions[
            "score_gap_actual"
        ],
        test_predictions[
            "derived_gap_from_score_predictions"
        ],
    )

    direct_abs_metrics = metrics(
        test_predictions[
            "absolute_gap_actual"
        ],
        test_predictions[
            "absolute_gap_predicted"
        ],
    )

    derived_abs_metrics = metrics(
        test_predictions[
            "absolute_gap_actual"
        ],
        test_predictions[
            "derived_absolute_gap_from_score_predictions"
        ],
    )

    test_predictions.to_csv(
        REPORT_DIR
        / "rf_v01_test_predictions.csv",
        index=False,
    )

    # =========================================================================
    # FINAL RESULTS TABLE
    # =========================================================================

    final_results = pd.DataFrame(
        list(
            final_rows.values()
        )
    )

    final_results.to_csv(
        REPORT_DIR
        / "rf_v01_final_test_results.csv",
        index=False,
    )

    coherence = pd.DataFrame(
        [
            {
                "target":
                    "score_gap",
                "prediction_method":
                    "direct_random_forest",
                **direct_gap_metrics,
            },
            {
                "target":
                    "score_gap",
                "prediction_method":
                    "derived_from_audience_minus_critic",
                **derived_gap_metrics,
            },
            {
                "target":
                    "absolute_gap",
                "prediction_method":
                    "direct_random_forest",
                **direct_abs_metrics,
            },
            {
                "target":
                    "absolute_gap",
                "prediction_method":
                    "derived_from_abs_audience_minus_critic",
                **derived_abs_metrics,
            },
        ]
    )

    coherence.to_csv(
        REPORT_DIR
        / "rf_v01_direct_vs_derived_gap_comparison.csv",
        index=False,
    )

    # =========================================================================
    # SAVE FINAL ARTIFACT
    # =========================================================================

    artifact = {
        "version":
            "rf_four_targets_70_20_10_v0.1",

        "input":
            str(INPUT),

        "input_sha256":
            sha256_file(
                INPUT
            ),

        "split_date_column":
            split_date_col,

        "train_end_date":
            str(
                train_end.date()
            ),

        "validation_end_date":
            str(
                validation_end.date()
            ),

        "selected_features":
            selected_features,

        "numeric_features":
            numeric_features,

        "categorical_features":
            categorical_features,

        "targets":
            TARGETS,

        "selected_configs":
            selected_configs,

        "preprocessor":
            final_preprocessor,

        "models":
            final_models,

        "random_state":
            RANDOM_STATE,
    }

    joblib.dump(
        artifact,
        MODEL_PATH,
    )

    # =========================================================================
    # SUMMARY JSON
    # =========================================================================

    summary = {
        "version":
            "rf_four_targets_70_20_10_v0.1",

        "input":
            str(INPUT),

        "input_sha256":
            sha256_file(
                INPUT
            ),

        "rows":
            int(
                len(df)
            ),

        "split_date_column":
            split_date_col,

        "train_end_date":
            str(
                train_end.date()
            ),

        "validation_end_date":
            str(
                validation_end.date()
            ),

        "split_counts": {
            str(k): int(v)
            for k, v
            in split_counts.items()
        },

        "split_percentages": {
            str(k): float(v)
            for k, v
            in split_pct.items()
        },

        "target_columns_in_predictors":
            0,

        "targets": (
            TARGETS
        ),

        "raw_predictor_count":
            len(
                selected_features
            ),

        "transformed_predictor_count":
            len(
                final_feature_names
            ),

        "selected_configs": {
            target:
                cfg["name"]
            for target, cfg
            in selected_configs.items()
        },

        "final_test_results":
            final_results.to_dict(
                orient="records"
            ),

        "gap_coherence_comparison":
            coherence.to_dict(
                orient="records"
            ),
    }

    (
        REPORT_DIR
        / "rf_v01_summary.json"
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
        "PASS — FOUR-TARGET RANDOM FOREST v0.1 COMPLETE"
    )
    print("=" * 78)

    print()
    print("Split:")
    print(
        f"  Train      : "
        f"{len(train):,} "
        f"({len(train)/len(df)*100:.3f}%)"
    )
    print(
        f"  Validation : "
        f"{len(val):,} "
        f"({len(val)/len(df)*100:.3f}%)"
    )
    print(
        f"  Test       : "
        f"{len(test):,} "
        f"({len(test)/len(df)*100:.3f}%)"
    )

    print()
    print(
        "TARGET LEAKAGE CHECK: PASS"
    )
    print(
        "Target columns present in X: 0"
    )

    print()
    print("FINAL TEST RESULTS")
    print(
        final_results.to_string(
            index=False
        )
    )

    print()
    print(
        "DIRECT VS DERIVED GAP COMPARISON"
    )
    print(
        coherence.to_string(
            index=False
        )
    )

    print()
    print(
        f"Model artifact:\n  "
        f"{MODEL_PATH}"
    )

    print()
    print(
        f"Reports:\n  "
        f"{REPORT_DIR}"
    )


if __name__ == "__main__":
    main()
