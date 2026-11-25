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

V01_ARTIFACT = (
    ROOT
    / "reports/rf_four_targets_70_20_10_v01/"
      "rf_four_targets_70_20_10_v01.joblib"
)

V04_FREEZE = (
    ROOT
    / "reports/rf_four_targets_70_20_10_v04/"
      "rf_v04_design_freeze.json"
)

OUTPUT_DIR = (
    ROOT
    / "reports/rf_four_targets_70_20_10_v05"
)

EXPECTED_MASTER_ROWS = 13180

# Entire temporal-backtest analysis is restricted to the original 70% train era.
DEVELOPMENT_CUTOFF = pd.Timestamp(
    "2015-06-11"
)

TARGETS = [
    "critic_score",
    "audience_score",
    "score_gap",
    "absolute_gap",
]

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

# Frozen historical forecasting exercises.
FOLDS = [
    {
        "fold":
            "BT1_1995_1999",

        "train_start":
            "1970-01-01",

        "train_end":
            "1994-12-31",

        "eval_start":
            "1995-01-01",

        "eval_end":
            "1999-12-31",
    },
    {
        "fold":
            "BT2_2000_2004",

        "train_start":
            "1970-01-01",

        "train_end":
            "1999-12-31",

        "eval_start":
            "2000-01-01",

        "eval_end":
            "2004-12-31",
    },
    {
        "fold":
            "BT3_2005_2008",

        "train_start":
            "1970-01-01",

        "train_end":
            "2004-12-31",

        "eval_start":
            "2005-01-01",

        "eval_end":
            "2008-12-31",
    },
    {
        "fold":
            "BT4_2009_2011",

        "train_start":
            "1970-01-01",

        "train_end":
            "2008-12-31",

        "eval_start":
            "2009-01-01",

        "eval_end":
            "2011-12-31",
    },
    {
        "fold":
            "BT5_2012_2015H1",

        "train_start":
            "1970-01-01",

        "train_end":
            "2011-12-31",

        "eval_start":
            "2012-01-01",

        "eval_end":
            "2015-06-11",
    },
]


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


def regression_metrics(
    y_true,
    y_pred,
):

    return {
        "mae":
            float(
                mean_absolute_error(
                    y_true,
                    y_pred,
                )
            ),

        "rmse":
            float(
                np.sqrt(
                    mean_squared_error(
                        y_true,
                        y_pred,
                    )
                )
            ),

        "median_ae":
            float(
                median_absolute_error(
                    y_true,
                    y_pred,
                )
            ),

        "r2":
            float(
                r2_score(
                    y_true,
                    y_pred,
                )
            ),
    }


def spearman_simple(
    x,
    y,
):
    """
    Spearman correlation without requiring scipy.
    """

    x = pd.Series(
        x
    ).rank(
        method="average"
    )

    y = pd.Series(
        y
    ).rank(
        method="average"
    )

    if (
        x.std() == 0
        or y.std() == 0
    ):
        return np.nan

    return float(
        np.corrcoef(
            x,
            y,
        )[0, 1]
    )


def temporal_classification(
    folds_beating_dummy,
    total_folds,
):
    """
    Descriptive classification only.
    Does not affect model selection.
    """

    if folds_beating_dummy == total_folds:
        return "robust_across_all_backtests"

    if folds_beating_dummy >= (
        total_folds - 1
    ):
        return "mostly_robust"

    if folds_beating_dummy >= 2:
        return "mixed_temporal_performance"

    return "weak_temporal_generalization"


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
        "DMC RANDOM FOREST v0.5"
    )
    print(
        "EXPANDING-WINDOW TEMPORAL BACKTESTING"
    )
    print("=" * 78)

    for path in [
        INPUT,
        V01_ARTIFACT,
        V04_FREEZE,
    ]:

        if not path.exists():
            raise FileNotFoundError(
                path
            )

    # =========================================================================
    # LOAD FREEZE ARTIFACT
    # =========================================================================

    freeze = json.loads(
        V04_FREEZE.read_text(
            encoding="utf-8",
        )
    )

    if (
        freeze[
            "status"
        ]
        != "TARGET_SPECIFICATION_FREEZE"
    ):
        raise RuntimeError(
            "v0.4 artifact is not marked "
            "TARGET_SPECIFICATION_FREEZE."
        )

    v01 = joblib.load(
        V01_ARTIFACT
    )

    example_model = next(
        iter(
            v01[
                "models"
            ].values()
        )
    )

    n_estimators = int(
        example_model.n_estimators
    )

    if n_estimators != 600:

        raise RuntimeError(
            f"Expected 600 trees; "
            f"found {n_estimators}."
        )

    print()
    print(
        f"Frozen RF tree count: "
        f"{n_estimators}"
    )

    print(
        f"Predetermined RF seeds: "
        f"{len(SEEDS)}"
    )

    print(
        f"Historical backtest folds: "
        f"{len(FOLDS)}"
    )

    print(
        "Hyperparameter tuning in v0.5: NO"
    )

    print(
        "Feature selection in v0.5: NO"
    )

    print(
        "Validation-period access in v0.5: NO"
    )

    print(
        "Final-test access in v0.5: NO"
    )

    # =========================================================================
    # TARGET-SPECIFIC FROZEN SPECIFICATIONS
    # =========================================================================

    target_specs = {}

    for target in TARGETS:

        if target not in freeze[
            "targets"
        ]:
            raise RuntimeError(
                f"Target missing from v0.4 freeze: "
                f"{target}"
            )

        info = freeze[
            "targets"
        ][
            target
        ]

        target_specs[
            target
        ] = {
            "feature_set_name":
                info[
                    "selected_feature_set"
                ],

            "features":
                list(
                    info[
                        "predictors"
                    ]
                ),

            "cfg":
                dict(
                    info[
                        "random_forest_configuration"
                    ]
                ),
        }

    all_enriched = list(
        target_specs[
            "critic_score"
        ][
            "features"
        ]
    )

    # Critic and absolute-gap were both frozen as all-enriched.
    if set(
        target_specs[
            "absolute_gap"
        ][
            "features"
        ]
    ) != set(
        all_enriched
    ):

        raise RuntimeError(
            "Unable to recover canonical "
            "all-enriched predictor set."
        )

    # Diagnostic comparators only.
    # They CANNOT reopen the v0.4 freeze.
    comparator_specs = {
        "audience_score": {
            "name":
                "all_enriched_diagnostic",

            "features":
                all_enriched,
        },

        "score_gap": {
            "name":
                "all_enriched_diagnostic",

            "features":
                all_enriched,
        },
    }

    # =========================================================================
    # LOAD DATA
    # =========================================================================

    df = pd.read_parquet(
        INPUT
    ).copy()

    if len(df) != EXPECTED_MASTER_ROWS:

        raise RuntimeError(
            f"Expected {EXPECTED_MASTER_ROWS:,} rows; "
            f"found {len(df):,}."
        )

    date_col = freeze[
        "split"
    ][
        "split_date_column"
    ]

    if date_col not in df.columns:

        raise KeyError(
            date_col
        )

    df[
        "_date"
    ] = pd.to_datetime(
        df[
            date_col
        ],
        errors="raise",
    ).dt.normalize()

    # =========================================================================
    # STRICT BACKTEST QUARANTINE
    # =========================================================================

    backtest_df = (
        df[
            df[
                "_date"
            ]
            <= DEVELOPMENT_CUTOFF
        ]
        .copy()
    )

    excluded_later_rows = (
        len(df)
        - len(
            backtest_df
        )
    )

    print()
    print("=" * 78)
    print(
        "BACKTEST QUARANTINE"
    )
    print("=" * 78)

    print(
        f"Master rows: "
        f"{len(df):,}"
    )

    print(
        f"Rows eligible for v0.5: "
        f"{len(backtest_df):,}"
    )

    print(
        f"Later validation/test rows excluded: "
        f"{excluded_later_rows:,}"
    )

    if len(
        backtest_df
    ) != 9226:

        raise RuntimeError(
            "Expected exactly 9,226 rows in "
            "the frozen 70% training era."
        )

    if (
        backtest_df[
            "_date"
        ].max()
        > DEVELOPMENT_CUTOFF
    ):

        raise RuntimeError(
            "Post-training-period observation "
            "entered v0.5."
        )

    print(
        "Development-era quarantine: PASS"
    )

    # =========================================================================
    # CREATE TARGETS INSIDE QUARANTINED DATA ONLY
    # =========================================================================

    backtest_df[
        "critic_score"
    ] = pd.to_numeric(
        backtest_df[
            "critic_score"
        ],
        errors="raise",
    )

    backtest_df[
        "audience_score"
    ] = pd.to_numeric(
        backtest_df[
            "audience_score"
        ],
        errors="raise",
    )

    backtest_df[
        "score_gap"
    ] = (
        backtest_df[
            "audience_score"
        ]
        - backtest_df[
            "critic_score"
        ]
    )

    backtest_df[
        "absolute_gap"
    ] = (
        backtest_df[
            "score_gap"
        ]
        .abs()
    )

    # =========================================================================
    # HARD LEAKAGE CHECK
    # =========================================================================

    for target in TARGETS:

        features = (
            target_specs[
                target
            ][
                "features"
            ]
        )

        overlap = (
            set(TARGETS)
            & set(features)
        )

        if overlap:

            raise RuntimeError(
                f"Target leakage for {target}: "
                + ", ".join(
                    sorted(
                        overlap
                    )
                )
            )

    print()
    print(
        "TARGET LEAKAGE CHECK: PASS"
    )

    print(
        "Target columns present in predictors: 0"
    )

    # =========================================================================
    # DETERMINE FEATURE TYPES FROM v0.1
    # =========================================================================

    original_numeric = set(
        v01[
            "numeric_features"
        ]
    )

    original_categorical = set(
        v01[
            "categorical_features"
        ]
    )

    # =========================================================================
    # UNIQUE FEATURE ARCHITECTURES
    # =========================================================================

    architectures = OrderedDict()

    for target in TARGETS:

        name = (
            target_specs[
                target
            ][
                "feature_set_name"
            ]
        )

        features = (
            target_specs[
                target
            ][
                "features"
            ]
        )

        architectures[
            name
        ] = features

    architectures[
        "all_enriched_diagnostic"
    ] = all_enriched

    print()
    print("FROZEN ARCHITECTURES")

    for name, features in (
        architectures.items()
    ):

        print(
            f"  {name:30s} "
            f"{len(features):3d} raw predictors"
        )

    # =========================================================================
    # FOLD MANIFEST
    # =========================================================================

    fold_rows = []

    for spec in FOLDS:

        train_start = pd.Timestamp(
            spec[
                "train_start"
            ]
        )

        train_end = pd.Timestamp(
            spec[
                "train_end"
            ]
        )

        eval_start = pd.Timestamp(
            spec[
                "eval_start"
            ]
        )

        eval_end = pd.Timestamp(
            spec[
                "eval_end"
            ]
        )

        train_mask = (
            (
                backtest_df[
                    "_date"
                ]
                >= train_start
            )
            & (
                backtest_df[
                    "_date"
                ]
                <= train_end
            )
        )

        eval_mask = (
            (
                backtest_df[
                    "_date"
                ]
                >= eval_start
            )
            & (
                backtest_df[
                    "_date"
                ]
                <= eval_end
            )
        )

        n_train = int(
            train_mask.sum()
        )

        n_eval = int(
            eval_mask.sum()
        )

        if n_train < 500:

            raise RuntimeError(
                f"{spec['fold']} has insufficient "
                f"training rows: {n_train}"
            )

        if n_eval < 100:

            raise RuntimeError(
                f"{spec['fold']} has insufficient "
                f"evaluation rows: {n_eval}"
            )

        overlap = int(
            (
                train_mask
                & eval_mask
            ).sum()
        )

        if overlap != 0:

            raise RuntimeError(
                f"Train/evaluation overlap "
                f"in {spec['fold']}."
            )

        fold_rows.append(
            {
                "fold":
                    spec[
                        "fold"
                    ],

                "train_start":
                    train_start.date(),

                "train_end":
                    train_end.date(),

                "eval_start":
                    eval_start.date(),

                "eval_end":
                    eval_end.date(),

                "train_rows":
                    n_train,

                "eval_rows":
                    n_eval,

                "eval_midpoint_year":
                    (
                        eval_start.year
                        + (
                            eval_end.year
                            - eval_start.year
                        )
                        / 2.0
                    ),
            }
        )

    fold_manifest = pd.DataFrame(
        fold_rows
    )

    fold_manifest.to_csv(
        OUTPUT_DIR
        / "rf_v05_backtest_fold_manifest.csv",
        index=False,
    )

    print()
    print("=" * 78)
    print(
        "BACKTEST FOLDS"
    )
    print("=" * 78)

    print(
        fold_manifest.to_string(
            index=False
        )
    )

    # =========================================================================
    # FITTING
    # =========================================================================

    seed_metric_rows = []

    ensemble_metric_rows = []

    prediction_blocks = []

    comparator_rows = []

    coherence_rows = []

    # Store selected-model ensemble predictions for coherence analysis.
    selected_ensemble_predictions = {}

    total_selected_fits = (
        len(FOLDS)
        * len(TARGETS)
        * len(SEEDS)
    )

    total_comparator_fits = (
        len(FOLDS)
        * len(comparator_specs)
        * len(SEEDS)
    )

    total_fits = (
        total_selected_fits
        + total_comparator_fits
    )

    completed = 0

    print()
    print("=" * 78)
    print(
        "EXPANDING-WINDOW BACKTEST FITS"
    )
    print("=" * 78)

    for fold_index, spec in enumerate(
        FOLDS
    ):

        fold_name = spec[
            "fold"
        ]

        train_start = pd.Timestamp(
            spec[
                "train_start"
            ]
        )

        train_end = pd.Timestamp(
            spec[
                "train_end"
            ]
        )

        eval_start = pd.Timestamp(
            spec[
                "eval_start"
            ]
        )

        eval_end = pd.Timestamp(
            spec[
                "eval_end"
            ]
        )

        train = backtest_df[
            (
                backtest_df[
                    "_date"
                ]
                >= train_start
            )
            & (
                backtest_df[
                    "_date"
                ]
                <= train_end
            )
        ].copy()

        evaluation = backtest_df[
            (
                backtest_df[
                    "_date"
                ]
                >= eval_start
            )
            & (
                backtest_df[
                    "_date"
                ]
                <= eval_end
            )
        ].copy()

        print()
        print("-" * 78)
        print(
            f"{fold_name}"
        )
        print(
            f"Train: {len(train):,} | "
            f"Evaluate: {len(evaluation):,}"
        )
        print("-" * 78)

        # ---------------------------------------------------------------------
        # Fit preprocessing once per architecture per fold
        # ---------------------------------------------------------------------

        matrices = {}

        for arch_name, features in (
            architectures.items()
        ):

            numeric = [
                c
                for c in features
                if c in original_numeric
            ]

            categorical = [
                c
                for c in features
                if c in original_categorical
            ]

            unknown = (
                set(features)
                - set(numeric)
                - set(categorical)
            )

            if unknown:

                raise RuntimeError(
                    f"Feature type unknown in "
                    f"{arch_name}: "
                    + ", ".join(
                        sorted(
                            unknown
                        )
                    )
                )

            preprocessor = (
                make_preprocessor(
                    numeric,
                    categorical,
                )
            )

            X_train = (
                train[
                    features
                ]
                .copy()
            )

            X_eval = (
                evaluation[
                    features
                ]
                .copy()
            )

            X_train_t = (
                preprocessor
                .fit_transform(
                    X_train
                )
            )

            X_eval_t = (
                preprocessor
                .transform(
                    X_eval
                )
            )

            matrices[
                arch_name
            ] = (
                X_train_t,
                X_eval_t,
            )

        # ---------------------------------------------------------------------
        # Frozen target-specific models
        # ---------------------------------------------------------------------

        for target in TARGETS:

            spec_info = (
                target_specs[
                    target
                ]
            )

            feature_set_name = (
                spec_info[
                    "feature_set_name"
                ]
            )

            cfg = spec_info[
                "cfg"
            ]

            (
                X_train_t,
                X_eval_t,
            ) = matrices[
                feature_set_name
            ]

            y_train = (
                train[
                    target
                ]
                .to_numpy(
                    dtype=float
                )
            )

            y_eval = (
                evaluation[
                    target
                ]
                .to_numpy(
                    dtype=float
                )
            )

            # Fold-local median baseline.
            dummy = DummyRegressor(
                strategy="median"
            )

            dummy.fit(
                np.zeros(
                    (
                        len(y_train),
                        1,
                    )
                ),
                y_train,
            )

            dummy_pred = (
                dummy.predict(
                    np.zeros(
                        (
                            len(y_eval),
                            1,
                        )
                    )
                )
            )

            dummy_metrics = (
                regression_metrics(
                    y_eval,
                    dummy_pred,
                )
            )

            seed_predictions = []

            for seed in SEEDS:

                model = make_rf(
                    cfg=cfg,
                    n_estimators=n_estimators,
                    seed=seed,
                )

                start = time.time()

                model.fit(
                    X_train_t,
                    y_train,
                )

                pred = model.predict(
                    X_eval_t
                )

                elapsed = (
                    time.time()
                    - start
                )

                m = regression_metrics(
                    y_eval,
                    pred,
                )

                seed_metric_rows.append(
                    {
                        "fold":
                            fold_name,

                        "target":
                            target,

                        "model_role":
                            "frozen_selected",

                        "feature_set":
                            feature_set_name,

                        "seed":
                            seed,

                        "eval_rows":
                            len(y_eval),

                        "mae":
                            m[
                                "mae"
                            ],

                        "rmse":
                            m[
                                "rmse"
                            ],

                        "median_ae":
                            m[
                                "median_ae"
                            ],

                        "r2":
                            m[
                                "r2"
                            ],

                        "dummy_mae":
                            dummy_metrics[
                                "mae"
                            ],

                        "mae_improvement_vs_dummy":
                            (
                                dummy_metrics[
                                    "mae"
                                ]
                                - m[
                                    "mae"
                                ]
                            ),

                        "fit_seconds":
                            elapsed,
                    }
                )

                seed_predictions.append(
                    pred
                )

                completed += 1

            seed_matrix = np.column_stack(
                seed_predictions
            )

            ensemble_pred = (
                seed_matrix.mean(
                    axis=1
                )
            )

            selected_ensemble_predictions[
                (
                    fold_name,
                    target,
                )
            ] = ensemble_pred

            ensemble_m = (
                regression_metrics(
                    y_eval,
                    ensemble_pred,
                )
            )

            skill = (
                1.0
                - (
                    ensemble_m[
                        "mae"
                    ]
                    / dummy_metrics[
                        "mae"
                    ]
                )
            )

            ensemble_metric_rows.append(
                {
                    "fold":
                        fold_name,

                    "target":
                        target,

                    "model_role":
                        "frozen_selected",

                    "feature_set":
                        feature_set_name,

                    "train_rows":
                        len(train),

                    "eval_rows":
                        len(evaluation),

                    "train_end":
                        train_end.date(),

                    "eval_start":
                        eval_start.date(),

                    "eval_end":
                        eval_end.date(),

                    "eval_midpoint_year":
                        fold_manifest.loc[
                            fold_manifest[
                                "fold"
                            ]
                            == fold_name,
                            "eval_midpoint_year",
                        ].iloc[0],

                    "mae":
                        ensemble_m[
                            "mae"
                        ],

                    "rmse":
                        ensemble_m[
                            "rmse"
                        ],

                    "median_ae":
                        ensemble_m[
                            "median_ae"
                        ],

                    "r2":
                        ensemble_m[
                            "r2"
                        ],

                    "dummy_mae":
                        dummy_metrics[
                            "mae"
                        ],

                    "mae_improvement_vs_dummy":
                        (
                            dummy_metrics[
                                "mae"
                            ]
                            - ensemble_m[
                                "mae"
                            ]
                        ),

                    "mae_skill_fraction":
                        skill,

                    "beats_dummy":
                        bool(
                            ensemble_m[
                                "mae"
                            ]
                            < dummy_metrics[
                                "mae"
                            ]
                        ),

                    "n_seeds":
                        len(SEEDS),
                }
            )

            # Store per-film ensemble predictions.
            ids = [
                c
                for c in [
                    "film_id",
                    "imdb_id",
                    "title",
                    date_col,
                    "release_year",
                ]
                if c
                in evaluation.columns
            ]

            block = (
                evaluation[
                    ids
                ]
                .copy()
                .reset_index(
                    drop=True
                )
            )

            block[
                "fold"
            ] = fold_name

            block[
                "target"
            ] = target

            block[
                "feature_set"
            ] = feature_set_name

            block[
                "actual"
            ] = y_eval

            block[
                "prediction"
            ] = ensemble_pred

            block[
                "absolute_error"
            ] = np.abs(
                y_eval
                - ensemble_pred
            )

            prediction_blocks.append(
                block
            )

        # ---------------------------------------------------------------------
        # Diagnostic all-enriched comparators
        #
        # These CANNOT change v0.4 specifications.
        # ---------------------------------------------------------------------

        for target, comparator in (
            comparator_specs.items()
        ):

            cfg = (
                target_specs[
                    target
                ][
                    "cfg"
                ]
            )

            (
                X_train_t,
                X_eval_t,
            ) = matrices[
                comparator[
                    "name"
                ]
            ]

            y_train = (
                train[
                    target
                ]
                .to_numpy(
                    dtype=float
                )
            )

            y_eval = (
                evaluation[
                    target
                ]
                .to_numpy(
                    dtype=float
                )
            )

            comparator_seed_predictions = []

            for seed in SEEDS:

                model = make_rf(
                    cfg=cfg,
                    n_estimators=n_estimators,
                    seed=seed,
                )

                model.fit(
                    X_train_t,
                    y_train,
                )

                pred = model.predict(
                    X_eval_t
                )

                comparator_seed_predictions.append(
                    pred
                )

                completed += 1

            comparator_pred = (
                np.column_stack(
                    comparator_seed_predictions
                )
                .mean(
                    axis=1
                )
            )

            selected_pred = (
                selected_ensemble_predictions[
                    (
                        fold_name,
                        target,
                    )
                ]
            )

            selected_mae = (
                mean_absolute_error(
                    y_eval,
                    selected_pred,
                )
            )

            comparator_mae = (
                mean_absolute_error(
                    y_eval,
                    comparator_pred,
                )
            )

            comparator_rows.append(
                {
                    "fold":
                        fold_name,

                    "target":
                        target,

                    "frozen_feature_set":
                        target_specs[
                            target
                        ][
                            "feature_set_name"
                        ],

                    "diagnostic_comparator":
                        "all_enriched",

                    "frozen_mae":
                        selected_mae,

                    "all_enriched_mae":
                        comparator_mae,

                    # Positive means v0.4 frozen pruning wins.
                    "mae_advantage_of_frozen_spec":
                        (
                            comparator_mae
                            - selected_mae
                        ),

                    "frozen_spec_better":
                        bool(
                            selected_mae
                            < comparator_mae
                        ),
                }
            )

        # ---------------------------------------------------------------------
        # Direct-vs-derived reception-gap diagnostics
        # ---------------------------------------------------------------------

        critic_pred = (
            selected_ensemble_predictions[
                (
                    fold_name,
                    "critic_score",
                )
            ]
        )

        audience_pred = (
            selected_ensemble_predictions[
                (
                    fold_name,
                    "audience_score",
                )
            ]
        )

        direct_gap_pred = (
            selected_ensemble_predictions[
                (
                    fold_name,
                    "score_gap",
                )
            ]
        )

        direct_abs_pred = (
            selected_ensemble_predictions[
                (
                    fold_name,
                    "absolute_gap",
                )
            ]
        )

        derived_gap_pred = (
            audience_pred
            - critic_pred
        )

        derived_abs_pred = (
            np.abs(
                derived_gap_pred
            )
        )

        actual_gap = (
            evaluation[
                "score_gap"
            ]
            .to_numpy(
                dtype=float
            )
        )

        actual_abs = (
            evaluation[
                "absolute_gap"
            ]
            .to_numpy(
                dtype=float
            )
        )

        for outcome, actual, direct, derived in [
            (
                "score_gap",
                actual_gap,
                direct_gap_pred,
                derived_gap_pred,
            ),
            (
                "absolute_gap",
                actual_abs,
                direct_abs_pred,
                derived_abs_pred,
            ),
        ]:

            direct_m = (
                regression_metrics(
                    actual,
                    direct,
                )
            )

            derived_m = (
                regression_metrics(
                    actual,
                    derived,
                )
            )

            coherence_rows.append(
                {
                    "fold":
                        fold_name,

                    "target":
                        outcome,

                    "direct_mae":
                        direct_m[
                            "mae"
                        ],

                    "derived_mae":
                        derived_m[
                            "mae"
                        ],

                    "derived_minus_direct_mae":
                        (
                            derived_m[
                                "mae"
                            ]
                            - direct_m[
                                "mae"
                            ]
                        ),

                    "better_method":
                        (
                            "derived"
                            if derived_m[
                                "mae"
                            ]
                            < direct_m[
                                "mae"
                            ]
                            else
                            "direct"
                        ),

                    "direct_rmse":
                        direct_m[
                            "rmse"
                        ],

                    "derived_rmse":
                        derived_m[
                            "rmse"
                        ],

                    "direct_r2":
                        direct_m[
                            "r2"
                        ],

                    "derived_r2":
                        derived_m[
                            "r2"
                        ],
                }
            )

        print(
            f"Completed fits: "
            f"{completed}/{total_fits}"
        )

    # =========================================================================
    # SAVE SEED-LEVEL RESULTS
    # =========================================================================

    seed_metrics = pd.DataFrame(
        seed_metric_rows
    )

    seed_metrics.to_csv(
        OUTPUT_DIR
        / "rf_v05_seed_level_backtest_metrics.csv",
        index=False,
    )

    ensemble_metrics = pd.DataFrame(
        ensemble_metric_rows
    )

    ensemble_metrics.to_csv(
        OUTPUT_DIR
        / "rf_v05_fold_ensemble_metrics.csv",
        index=False,
    )

    comparator_results = pd.DataFrame(
        comparator_rows
    )

    comparator_results.to_csv(
        OUTPUT_DIR
        / "rf_v05_frozen_vs_all_enriched_diagnostic.csv",
        index=False,
    )

    coherence = pd.DataFrame(
        coherence_rows
    )

    coherence.to_csv(
        OUTPUT_DIR
        / "rf_v05_direct_vs_derived_gap_backtests.csv",
        index=False,
    )

    predictions = pd.concat(
        prediction_blocks,
        ignore_index=True,
    )

    predictions.to_csv(
        OUTPUT_DIR
        / "rf_v05_backtest_predictions.csv.gz",
        index=False,
        compression="gzip",
    )

    # =========================================================================
    # TEMPORAL ROBUSTNESS SUMMARY
    # =========================================================================

    robustness_rows = []

    for target in TARGETS:

        g = (
            ensemble_metrics[
                ensemble_metrics[
                    "target"
                ]
                == target
            ]
            .sort_values(
                "eval_midpoint_year"
            )
            .copy()
        )

        if len(g) != len(FOLDS):

            raise RuntimeError(
                f"Unexpected fold count "
                f"for {target}."
            )

        folds_beating_dummy = int(
            g[
                "beats_dummy"
            ]
            .sum()
        )

        # Pooled predictions over disjoint evaluation windows.
        p = predictions[
            predictions[
                "target"
            ]
            == target
        ]

        pooled = regression_metrics(
            p[
                "actual"
            ],
            p[
                "prediction"
            ],
        )

        robustness_rows.append(
            {
                "target":
                    target,

                "feature_set":
                    target_specs[
                        target
                    ][
                        "feature_set_name"
                    ],

                "n_backtest_folds":
                    len(g),

                "mean_fold_mae":
                    float(
                        g[
                            "mae"
                        ]
                        .mean()
                    ),

                "sd_fold_mae":
                    float(
                        g[
                            "mae"
                        ]
                        .std(
                            ddof=1
                        )
                    ),

                "min_fold_mae":
                    float(
                        g[
                            "mae"
                        ]
                        .min()
                    ),

                "max_fold_mae":
                    float(
                        g[
                            "mae"
                        ]
                        .max()
                    ),

                "mean_mae_skill_fraction":
                    float(
                        g[
                            "mae_skill_fraction"
                        ]
                        .mean()
                    ),

                "min_mae_skill_fraction":
                    float(
                        g[
                            "mae_skill_fraction"
                        ]
                        .min()
                    ),

                "max_mae_skill_fraction":
                    float(
                        g[
                            "mae_skill_fraction"
                        ]
                        .max()
                    ),

                "folds_beating_dummy":
                    folds_beating_dummy,

                "pooled_mae":
                    pooled[
                        "mae"
                    ],

                "pooled_rmse":
                    pooled[
                        "rmse"
                    ],

                "pooled_r2":
                    pooled[
                        "r2"
                    ],

                "spearman_eval_year_vs_mae":
                    spearman_simple(
                        g[
                            "eval_midpoint_year"
                        ],
                        g[
                            "mae"
                        ],
                    ),

                "spearman_eval_year_vs_skill":
                    spearman_simple(
                        g[
                            "eval_midpoint_year"
                        ],
                        g[
                            "mae_skill_fraction"
                        ],
                    ),

                "temporal_classification":
                    temporal_classification(
                        folds_beating_dummy,
                        len(g),
                    ),
            }
        )

    robustness = pd.DataFrame(
        robustness_rows
    )

    robustness.to_csv(
        OUTPUT_DIR
        / "rf_v05_temporal_robustness_summary.csv",
        index=False,
    )

    # =========================================================================
    # FROZEN-SPEC COMPARATOR SUMMARY
    # =========================================================================

    comparator_summary_rows = []

    for target in [
        "audience_score",
        "score_gap",
    ]:

        g = comparator_results[
            comparator_results[
                "target"
            ]
            == target
        ].copy()

        comparator_summary_rows.append(
            {
                "target":
                    target,

                "frozen_feature_set":
                    g[
                        "frozen_feature_set"
                    ].iloc[0],

                "n_backtests":
                    len(g),

                "frozen_spec_win_count":
                    int(
                        g[
                            "frozen_spec_better"
                        ]
                        .sum()
                    ),

                "mean_mae_advantage_of_frozen_spec":
                    float(
                        g[
                            "mae_advantage_of_frozen_spec"
                        ]
                        .mean()
                    ),

                "median_mae_advantage_of_frozen_spec":
                    float(
                        g[
                            "mae_advantage_of_frozen_spec"
                        ]
                        .median()
                    ),

                "min_mae_advantage_of_frozen_spec":
                    float(
                        g[
                            "mae_advantage_of_frozen_spec"
                        ]
                        .min()
                    ),

                "max_mae_advantage_of_frozen_spec":
                    float(
                        g[
                            "mae_advantage_of_frozen_spec"
                        ]
                        .max()
                    ),
            }
        )

    comparator_summary = pd.DataFrame(
        comparator_summary_rows
    )

    comparator_summary.to_csv(
        OUTPUT_DIR
        / "rf_v05_frozen_spec_temporal_comparator_summary.csv",
        index=False,
    )

    # =========================================================================
    # DIRECT-vs-DERIVED SUMMARY
    # =========================================================================

    coherence_summary_rows = []

    for target in [
        "score_gap",
        "absolute_gap",
    ]:

        g = coherence[
            coherence[
                "target"
            ]
            == target
        ].copy()

        coherence_summary_rows.append(
            {
                "target":
                    target,

                "n_backtests":
                    len(g),

                "direct_win_count":
                    int(
                        (
                            g[
                                "better_method"
                            ]
                            == "direct"
                        )
                        .sum()
                    ),

                "derived_win_count":
                    int(
                        (
                            g[
                                "better_method"
                            ]
                            == "derived"
                        )
                        .sum()
                    ),

                "mean_derived_minus_direct_mae":
                    float(
                        g[
                            "derived_minus_direct_mae"
                        ]
                        .mean()
                    ),

                "median_derived_minus_direct_mae":
                    float(
                        g[
                            "derived_minus_direct_mae"
                        ]
                        .median()
                    ),
            }
        )

    coherence_summary = pd.DataFrame(
        coherence_summary_rows
    )

    coherence_summary.to_csv(
        OUTPUT_DIR
        / "rf_v05_direct_vs_derived_summary.csv",
        index=False,
    )

    # =========================================================================
    # MACHINE-READABLE SUMMARY
    # =========================================================================

    summary = {
        "version":
            "rf_four_targets_70_20_10_v0.5",

        "phase_type":
            "expanding_window_temporal_backtesting",

        "v04_freeze_sha256":
            sha256_file(
                V04_FREEZE
            ),

        "input_sha256":
            sha256_file(
                INPUT
            ),

        "trees_per_forest":
            n_estimators,

        "rf_seeds":
            SEEDS,

        "n_fixed_rf_fits":
            total_fits,

        "backtest_population":
            (
                "original 70% training era only; "
                "1970-01-01 through 2015-06-11"
            ),

        "validation_period_used":
            False,

        "final_test_used":
            False,

        "hyperparameter_tuning":
            False,

        "feature_selection":
            False,

        "v04_freeze_reopened":
            False,

        "folds":
            fold_manifest.to_dict(
                orient="records"
            ),

        "temporal_robustness":
            robustness.to_dict(
                orient="records"
            ),

        "frozen_spec_diagnostics":
            comparator_summary.to_dict(
                orient="records"
            ),

        "direct_vs_derived":
            coherence_summary.to_dict(
                orient="records"
            ),
    }

    (
        OUTPUT_DIR
        / "rf_v05_summary.json"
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
        "PASS — RANDOM FOREST v0.5 TEMPORAL BACKTEST COMPLETE"
    )
    print("=" * 78)

    print()
    print(
        f"Fixed RF fits completed: "
        f"{total_fits}"
    )

    print(
        f"Backtest folds: "
        f"{len(FOLDS)}"
    )

    print(
        f"RF seeds per specification/fold: "
        f"{len(SEEDS)}"
    )

    print()
    print(
        "Hyperparameter tuning: NO"
    )

    print(
        "Feature selection: NO"
    )

    print(
        "v0.4 design freeze reopened: NO"
    )

    print(
        "2015-06-12 onward used for modeling/evaluation: NO"
    )

    print()
    print(
        "TEMPORAL ROBUSTNESS SUMMARY"
    )

    print(
        robustness.to_string(
            index=False
        )
    )

    print()
    print(
        "FROZEN-SPEC DIAGNOSTIC COMPARISON"
    )

    print(
        comparator_summary.to_string(
            index=False
        )
    )

    print()
    print(
        "DIRECT VS DERIVED GAP SUMMARY"
    )

    print(
        coherence_summary.to_string(
            index=False
        )
    )

    print()
    print(
        f"Reports:\n  "
        f"{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
