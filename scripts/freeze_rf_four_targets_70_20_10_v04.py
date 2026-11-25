from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path(".").resolve()

V01_DIR = (
    ROOT
    / "reports/rf_four_targets_70_20_10_v01"
)

V03_DIR = (
    ROOT
    / "reports/rf_four_targets_70_20_10_v03"
)

OUTPUT_DIR = (
    ROOT
    / "reports/rf_four_targets_70_20_10_v04"
)

V01_ARTIFACT = (
    V01_DIR
    / "rf_four_targets_70_20_10_v01.joblib"
)

V03_ENSEMBLE_METRICS = (
    V03_DIR
    / "rf_v03_seed_ensemble_metrics.csv"
)

V03_SEED_METRICS = (
    V03_DIR
    / "rf_v03_seed_level_metrics.csv"
)

V03_STABILITY = (
    V03_DIR
    / "rf_v03_bootstrap_stability_results.csv"
)

V03_COMPACT = (
    V03_DIR
    / "rf_v03_compact_stability_table.csv"
)


# =============================================================================
# TARGETS
# =============================================================================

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


# =============================================================================
# PREDECLARED v0.4 TARGET-SPECIFIC RULES
# =============================================================================
#
# These rules are based on the already-completed v0.3 stability analysis.
#
# No performance search occurs here.
# No alternative features are invented here.
# No test-set rows are accessed here.
#
# critic_score:
#   retain all-enriched specification.
#
# audience_score:
#   remove release_year only if v0.3 confirms
#   release_year_drop_from_all = stable_negative.
#
# score_gap:
#   remove U.S.-timing pair only if v0.3 confirms
#   us_timing_drop_from_all = stable_negative.
#
# absolute_gap:
#   retain all-enriched only as weak benchmark;
#   do not optimize further based on tiny effects.
# =============================================================================

FREEZE_RULES = {
    "critic_score": {
        "default_feature_set":
            "all_enriched",

        "decision_contrast":
            "release_pattern_drop_from_all",

        "required_stability":
            "stable_positive",

        "selected_feature_set":
            "all_enriched",

        "reason":
            (
                "Retain full enriched specification. "
                "Release pattern showed robust positive "
                "incremental information, while no proposed "
                "pruning contrast justified removal."
            ),
    },

    "audience_score": {
        "default_feature_set":
            "all_enriched",

        "decision_contrast":
            "release_year_drop_from_all",

        "required_stability":
            "stable_negative",

        "selected_feature_set":
            "all_minus_release_year",

        "reason":
            (
                "Remove canonical release_year because "
                "v0.3 showed stable improvement when the "
                "feature was omitted."
            ),
    },

    "score_gap": {
        "default_feature_set":
            "all_enriched",

        "decision_contrast":
            "us_timing_drop_from_all",

        "required_stability":
            "stable_negative",

        "selected_feature_set":
            "all_minus_us_timing",

        "reason":
            (
                "Remove the two new U.S.-theatrical "
                "seasonality variables because v0.3 showed "
                "stable improvement when they were omitted."
            ),
    },

    "absolute_gap": {
        "default_feature_set":
            "all_enriched",

        "decision_contrast":
            None,

        "required_stability":
            None,

        "selected_feature_set":
            "all_enriched",

        "reason":
            (
                "Retain the existing enriched specification "
                "as a benchmark only. Predictive signal is "
                "weak and v0.4 does not optimize this target "
                "around very small ablation effects."
            ),
    },
}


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


def require_file(path: Path) -> None:

    if not path.exists():

        raise FileNotFoundError(
            path
        )


def get_one_row(
    df: pd.DataFrame,
    **conditions,
) -> pd.Series:

    mask = pd.Series(
        True,
        index=df.index,
    )

    for column, value in (
        conditions.items()
    ):

        mask &= (
            df[column]
            == value
        )

    out = df.loc[
        mask
    ]

    if len(out) != 1:

        raise RuntimeError(
            "Expected exactly one row for "
            f"{conditions}; found {len(out)}."
        )

    return out.iloc[0]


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
        "DMC RANDOM FOREST v0.4"
    )
    print(
        "TARGET-SPECIFIC SPECIFICATION FREEZE"
    )
    print("=" * 78)

    required_files = [
        V01_ARTIFACT,
        V03_ENSEMBLE_METRICS,
        V03_SEED_METRICS,
        V03_STABILITY,
        V03_COMPACT,
    ]

    for path in required_files:

        require_file(
            path
        )

    print()
    print(
        "Required v0.1/v0.3 artifacts found: PASS"
    )

    print(
        "Random Forest fitting in v0.4: NO"
    )

    print(
        "Hyperparameter tuning in v0.4: NO"
    )

    print(
        "Final 10% test access in v0.4: NO"
    )

    # =========================================================================
    # LOAD FROZEN v0.1 MODEL DESIGN
    # =========================================================================

    artifact = joblib.load(
        V01_ARTIFACT
    )

    all_features = list(
        artifact[
            "selected_features"
        ]
    )

    numeric_features = list(
        artifact[
            "numeric_features"
        ]
    )

    categorical_features = list(
        artifact[
            "categorical_features"
        ]
    )

    selected_configs = artifact[
        "selected_configs"
    ]

    split_date_column = artifact[
        "split_date_column"
    ]

    train_end_date = artifact[
        "train_end_date"
    ]

    validation_end_date = artifact[
        "validation_end_date"
    ]

    # =========================================================================
    # RECONSTRUCT ONLY THE FEATURE SETS NEEDED FOR v0.4
    # =========================================================================

    feature_sets = {
        "all_enriched":
            list(
                all_features
            ),

        "all_minus_release_year":
            [
                c
                for c in all_features
                if c
                != "release_year"
            ],

        "all_minus_us_timing":
            [
                c
                for c in all_features
                if c
                not in NEW_TIMING_FEATURES
            ],
    }

    # Assertions about exact intended omissions.
    removed_year = (
        set(
            feature_sets[
                "all_enriched"
            ]
        )
        - set(
            feature_sets[
                "all_minus_release_year"
            ]
        )
    )

    if removed_year != {
        "release_year"
    }:

        raise RuntimeError(
            "Unexpected release-year feature-set difference: "
            f"{removed_year}"
        )

    removed_timing = (
        set(
            feature_sets[
                "all_enriched"
            ]
        )
        - set(
            feature_sets[
                "all_minus_us_timing"
            ]
        )
    )

    expected_timing = set(
        NEW_TIMING_FEATURES
    )

    if removed_timing != expected_timing:

        raise RuntimeError(
            "Unexpected U.S.-timing feature-set difference.\n"
            f"Expected: {expected_timing}\n"
            f"Observed: {removed_timing}"
        )

    # =========================================================================
    # LOAD v0.3 VALIDATION EVIDENCE
    # =========================================================================

    ensemble_metrics = pd.read_csv(
        V03_ENSEMBLE_METRICS
    )

    seed_metrics = pd.read_csv(
        V03_SEED_METRICS
    )

    stability = pd.read_csv(
        V03_STABILITY
    )

    compact = pd.read_csv(
        V03_COMPACT
    )

    # =========================================================================
    # VERIFY v0.3 DESIGN-FREEZE CONDITIONS
    # =========================================================================

    decision_rows = []

    print()
    print("=" * 78)
    print(
        "v0.3 STABILITY-GATE VERIFICATION"
    )
    print("=" * 78)

    for target in TARGETS:

        rule = FREEZE_RULES[
            target
        ]

        contrast = rule[
            "decision_contrast"
        ]

        required_stability = rule[
            "required_stability"
        ]

        if contrast is None:

            observed_stability = (
                "not_applicable"
            )

            gate_pass = True

            mean_improvement = np.nan
            seed_fraction = np.nan
            film_low = np.nan
            film_high = np.nan
            month_low = np.nan
            month_high = np.nan

        else:

            row = get_one_row(
                stability,
                target=target,
                contrast=contrast,
            )

            observed_stability = str(
                row[
                    "stability_class"
                ]
            )

            gate_pass = (
                observed_stability
                == required_stability
            )

            mean_improvement = float(
                row[
                    "mean_mae_improvement"
                ]
            )

            seed_fraction = float(
                row[
                    "positive_seed_fraction"
                ]
            )

            film_low = float(
                row[
                    "film_bootstrap_ci_low"
                ]
            )

            film_high = float(
                row[
                    "film_bootstrap_ci_high"
                ]
            )

            month_low = float(
                row[
                    "month_cluster_ci_low"
                ]
            )

            month_high = float(
                row[
                    "month_cluster_ci_high"
                ]
            )

        decision_rows.append(
            {
                "target":
                    target,

                "decision_contrast":
                    contrast,

                "required_stability":
                    required_stability,

                "observed_stability":
                    observed_stability,

                "gate_pass":
                    gate_pass,

                "mean_mae_improvement":
                    mean_improvement,

                "positive_seed_fraction":
                    seed_fraction,

                "film_ci_low":
                    film_low,

                "film_ci_high":
                    film_high,

                "month_ci_low":
                    month_low,

                "month_ci_high":
                    month_high,

                "selected_feature_set":
                    rule[
                        "selected_feature_set"
                    ],

                "reason":
                    rule[
                        "reason"
                    ],
            }
        )

        print()
        print(
            f"{target}"
        )

        print(
            f"  selected feature set : "
            f"{rule['selected_feature_set']}"
        )

        print(
            f"  decision contrast    : "
            f"{contrast}"
        )

        print(
            f"  required stability   : "
            f"{required_stability}"
        )

        print(
            f"  observed stability   : "
            f"{observed_stability}"
        )

        print(
            f"  gate                 : "
            f"{'PASS' if gate_pass else 'FAIL'}"
        )

        if not gate_pass:

            raise RuntimeError(
                f"Freeze gate failed for {target}. "
                f"Required {required_stability}, "
                f"observed {observed_stability}."
            )

    decisions = pd.DataFrame(
        decision_rows
    )

    decisions.to_csv(
        OUTPUT_DIR
        / "rf_v04_specification_decisions.csv",
        index=False,
    )

    # =========================================================================
    # VALIDATION COMPARISON
    # =========================================================================

    comparison_rows = []

    print()
    print("=" * 78)
    print(
        "TARGET-SPECIFIC VALIDATION COMPARISON"
    )
    print("=" * 78)

    for target in TARGETS:

        selected_set = (
            FREEZE_RULES[
                target
            ][
                "selected_feature_set"
            ]
        )

        all_row = get_one_row(
            ensemble_metrics,
            target=target,
            feature_set="all_enriched",
        )

        selected_row = get_one_row(
            ensemble_metrics,
            target=target,
            feature_set=selected_set,
        )

        all_mae = float(
            all_row[
                "validation_mae"
            ]
        )

        selected_mae = float(
            selected_row[
                "validation_mae"
            ]
        )

        all_rmse = float(
            all_row[
                "validation_rmse"
            ]
        )

        selected_rmse = float(
            selected_row[
                "validation_rmse"
            ]
        )

        all_r2 = float(
            all_row[
                "validation_r2"
            ]
        )

        selected_r2 = float(
            selected_row[
                "validation_r2"
            ]
        )

        comparison_rows.append(
            {
                "target":
                    target,

                "baseline_feature_set":
                    "all_enriched",

                "selected_feature_set":
                    selected_set,

                "all_enriched_mae":
                    all_mae,

                "selected_mae":
                    selected_mae,

                "mae_improvement":
                    (
                        all_mae
                        - selected_mae
                    ),

                "all_enriched_rmse":
                    all_rmse,

                "selected_rmse":
                    selected_rmse,

                "rmse_improvement":
                    (
                        all_rmse
                        - selected_rmse
                    ),

                "all_enriched_r2":
                    all_r2,

                "selected_r2":
                    selected_r2,

                "r2_change":
                    (
                        selected_r2
                        - all_r2
                    ),
            }
        )

        print()
        print(
            f"{target}"
        )

        print(
            f"  selected specification : "
            f"{selected_set}"
        )

        print(
            f"  all-enriched MAE        : "
            f"{all_mae:.6f}"
        )

        print(
            f"  selected MAE            : "
            f"{selected_mae:.6f}"
        )

        print(
            f"  MAE improvement         : "
            f"{all_mae - selected_mae:+.6f}"
        )

        print(
            f"  selected RMSE           : "
            f"{selected_rmse:.6f}"
        )

        print(
            f"  selected R²             : "
            f"{selected_r2:.6f}"
        )

    comparison = pd.DataFrame(
        comparison_rows
    )

    comparison.to_csv(
        OUTPUT_DIR
        / "rf_v04_target_specific_validation_comparison.csv",
        index=False,
    )

    # =========================================================================
    # SEED-LEVEL SELECTED-SPECIFICATION STABILITY
    # =========================================================================

    seed_summary_rows = []

    for target in TARGETS:

        selected_set = (
            FREEZE_RULES[
                target
            ][
                "selected_feature_set"
            ]
        )

        block = (
            seed_metrics[
                (
                    seed_metrics[
                        "target"
                    ]
                    == target
                )
                & (
                    seed_metrics[
                        "feature_set"
                    ]
                    == selected_set
                )
            ]
            .copy()
        )

        if block.empty:

            raise RuntimeError(
                f"No seed metrics for "
                f"{target} / {selected_set}"
            )

        seed_summary_rows.append(
            {
                "target":
                    target,

                "selected_feature_set":
                    selected_set,

                "n_seeds":
                    int(
                        len(block)
                    ),

                "mean_validation_mae":
                    float(
                        block[
                            "validation_mae"
                        ]
                        .mean()
                    ),

                "sd_validation_mae":
                    float(
                        block[
                            "validation_mae"
                        ]
                        .std(
                            ddof=1
                        )
                    ),

                "min_validation_mae":
                    float(
                        block[
                            "validation_mae"
                        ]
                        .min()
                    ),

                "max_validation_mae":
                    float(
                        block[
                            "validation_mae"
                        ]
                        .max()
                    ),

                "mean_validation_rmse":
                    float(
                        block[
                            "validation_rmse"
                        ]
                        .mean()
                    ),

                "mean_validation_r2":
                    float(
                        block[
                            "validation_r2"
                        ]
                        .mean()
                    ),
            }
        )

    seed_summary = pd.DataFrame(
        seed_summary_rows
    )

    seed_summary.to_csv(
        OUTPUT_DIR
        / "rf_v04_selected_spec_seed_stability.csv",
        index=False,
    )

    # =========================================================================
    # TARGET-SPECIFIC PREDICTOR MANIFEST
    # =========================================================================

    manifest_rows = []

    for target in TARGETS:

        selected_set = (
            FREEZE_RULES[
                target
            ][
                "selected_feature_set"
            ]
        )

        selected_target_features = (
            feature_sets[
                selected_set
            ]
        )

        for feature in all_features:

            manifest_rows.append(
                {
                    "target":
                        target,

                    "feature":
                        feature,

                    "selected":
                        (
                            feature
                            in selected_target_features
                        ),

                    "feature_type":
                        (
                            "numeric"
                            if feature
                            in numeric_features

                            else
                            "categorical"
                            if feature
                            in categorical_features

                            else
                            "unknown"
                        ),

                    "selected_feature_set":
                        selected_set,
                }
            )

    manifest = pd.DataFrame(
        manifest_rows
    )

    manifest.to_csv(
        OUTPUT_DIR
        / "rf_v04_target_specific_predictor_manifest.csv",
        index=False,
    )

    # =========================================================================
    # COMPACT FREEZE TABLE
    # =========================================================================

    freeze_rows = []

    for target in TARGETS:

        selected_set = (
            FREEZE_RULES[
                target
            ][
                "selected_feature_set"
            ]
        )

        features = (
            feature_sets[
                selected_set
            ]
        )

        cfg = (
            selected_configs[
                target
            ]
        )

        validation_row = (
            comparison[
                comparison[
                    "target"
                ]
                == target
            ]
            .iloc[0]
        )

        freeze_rows.append(
            {
                "target":
                    target,

                "feature_set":
                    selected_set,

                "raw_predictor_count":
                    len(
                        features
                    ),

                "excluded_predictors":
                    "|".join(
                        sorted(
                            set(
                                all_features
                            )
                            - set(
                                features
                            )
                        )
                    ),

                "rf_config_name":
                    cfg[
                        "name"
                    ],

                "max_depth":
                    cfg[
                        "max_depth"
                    ],

                "min_samples_leaf":
                    cfg[
                        "min_samples_leaf"
                    ],

                "max_features":
                    cfg[
                        "max_features"
                    ],

                "max_samples":
                    cfg[
                        "max_samples"
                    ],

                "validation_mae":
                    float(
                        validation_row[
                            "selected_mae"
                        ]
                    ),

                "validation_rmse":
                    float(
                        validation_row[
                            "selected_rmse"
                        ]
                    ),

                "validation_r2":
                    float(
                        validation_row[
                            "selected_r2"
                        ]
                    ),

                "interpretive_status":
                    (
                        "weak_benchmark"
                        if target
                        == "absolute_gap"
                        else
                        "primary_target_specific_specification"
                    ),
            }
        )

    freeze_table = pd.DataFrame(
        freeze_rows
    )

    freeze_table.to_csv(
        OUTPUT_DIR
        / "rf_v04_design_freeze_table.csv",
        index=False,
    )

    # =========================================================================
    # MACHINE-READABLE FREEZE ARTIFACT
    # =========================================================================

    freeze_artifact = {
        "version":
            "rf_four_targets_70_20_10_v0.4",

        "status":
            "TARGET_SPECIFICATION_FREEZE",

        "model_fitting_performed":
            False,

        "hyperparameter_search_performed":
            False,

        "test_set_accessed":
            False,

        "split": {
            "split_date_column":
                split_date_column,

            "training_end":
                str(
                    train_end_date
                ),

            "validation_end":
                str(
                    validation_end_date
                ),

            "design":
                "chronological_70_20_10",
        },

        "targets": {},

        "source_artifacts": {
            "v01_artifact": {
                "path":
                    str(
                        V01_ARTIFACT
                    ),

                "sha256":
                    sha256_file(
                        V01_ARTIFACT
                    ),
            },

            "v03_ensemble_metrics": {
                "path":
                    str(
                        V03_ENSEMBLE_METRICS
                    ),

                "sha256":
                    sha256_file(
                        V03_ENSEMBLE_METRICS
                    ),
            },

            "v03_seed_metrics": {
                "path":
                    str(
                        V03_SEED_METRICS
                    ),

                "sha256":
                    sha256_file(
                        V03_SEED_METRICS
                    ),
            },

            "v03_stability": {
                "path":
                    str(
                        V03_STABILITY
                    ),

                "sha256":
                    sha256_file(
                        V03_STABILITY
                    ),
            },
        },
    }

    for target in TARGETS:

        selected_set = (
            FREEZE_RULES[
                target
            ][
                "selected_feature_set"
            ]
        )

        features = list(
            feature_sets[
                selected_set
            ]
        )

        cfg = dict(
            selected_configs[
                target
            ]
        )

        comparison_row = (
            comparison[
                comparison[
                    "target"
                ]
                == target
            ]
            .iloc[0]
        )

        freeze_artifact[
            "targets"
        ][
            target
        ] = {
            "selected_feature_set":
                selected_set,

            "predictors":
                features,

            "excluded_from_all_enriched":
                sorted(
                    set(
                        all_features
                    )
                    - set(
                        features
                    )
                ),

            "random_forest_configuration":
                cfg,

            "validation_metrics_seed_ensemble": {
                "mae":
                    float(
                        comparison_row[
                            "selected_mae"
                        ]
                    ),

                "rmse":
                    float(
                        comparison_row[
                            "selected_rmse"
                        ]
                    ),

                "r2":
                    float(
                        comparison_row[
                            "selected_r2"
                        ]
                    ),
            },

            "freeze_reason":
                FREEZE_RULES[
                    target
                ][
                    "reason"
                ],
        }

    freeze_json_path = (
        OUTPUT_DIR
        / "rf_v04_design_freeze.json"
    )

    freeze_json_path.write_text(
        json.dumps(
            freeze_artifact,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    # =========================================================================
    # HUMAN-READABLE METHODS RECORD
    # =========================================================================

    methods_lines = [
        "DMC RANDOM FOREST v0.4 — TARGET-SPECIFIC SPECIFICATION FREEZE",
        "",
        "No models were fitted in this phase.",
        "No hyperparameters were tuned in this phase.",
        "No final-test observations or predictions were accessed in this phase.",
        "",
        "Frozen target-specific specifications:",
    ]

    for _, row in (
        freeze_table.iterrows()
    ):

        methods_lines.extend(
            [
                "",
                f"{row['target']}:",
                f"  feature_set = {row['feature_set']}",
                f"  raw_predictors = {row['raw_predictor_count']}",
                f"  excluded = {row['excluded_predictors'] or 'none'}",
                f"  RF configuration = {row['rf_config_name']}",
                f"  validation MAE = {row['validation_mae']:.6f}",
                f"  validation RMSE = {row['validation_rmse']:.6f}",
                f"  validation R2 = {row['validation_r2']:.6f}",
            ]
        )

    methods_lines.extend(
        [
            "",
            "Selection logic:",
            (
                "critic_score retained the all-enriched specification; "
                "release pattern had stable positive incremental value, "
                "and no robust pruning rule justified further removal."
            ),
            (
                "audience_score removed release_year because its omission "
                "was stable-negative under the original inclusion contrast "
                "across RF seeds and both bootstrap procedures."
            ),
            (
                "score_gap removed the U.S.-theatrical sine/cosine timing "
                "pair because its inclusion was stably detrimental in the "
                "full enriched model."
            ),
            (
                "absolute_gap retained the existing all-enriched model only "
                "as a weak benchmark because overall predictability remained "
                "near zero and further optimization was not justified."
            ),
            "",
            "STATUS: FREEZE READY",
        ]
    )

    (
        OUTPUT_DIR
        / "rf_v04_methods_freeze_record.txt"
    ).write_text(
        "\n".join(
            methods_lines
        ),
        encoding="utf-8",
    )

    # =========================================================================
    # CLOSEOUT
    # =========================================================================

    print()
    print("=" * 78)
    print(
        "PASS — RANDOM FOREST v0.4 TARGET-SPECIFIC FREEZE COMPLETE"
    )
    print("=" * 78)

    print()
    print(
        "Random Forest models fitted: 0"
    )

    print(
        "Hyperparameters tuned: NO"
    )

    print(
        "New predictors invented: NO"
    )

    print(
        "Final 10% test accessed: NO"
    )

    print()
    print(
        "FROZEN TARGET SPECIFICATIONS"
    )

    print(
        freeze_table[
            [
                "target",
                "feature_set",
                "raw_predictor_count",
                "excluded_predictors",
                "rf_config_name",
                "validation_mae",
                "validation_rmse",
                "validation_r2",
                "interpretive_status",
            ]
        ]
        .to_string(
            index=False
        )
    )

    print()
    print(
        "DESIGN FREEZE STATUS: READY"
    )

    print()
    print(
        f"Freeze artifact:\n  "
        f"{freeze_json_path}"
    )

    print()
    print(
        f"Reports:\n  "
        f"{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
