from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(".").resolve()

V03_DIR = (
    ROOT
    / "reports/rf_four_targets_70_20_10_v03"
)

SEED_STABILITY_PATH = (
    V03_DIR
    / "rf_v03_seed_stability_summary.csv"
)

SEED_METRICS_PATH = (
    V03_DIR
    / "rf_v03_seed_level_metrics.csv"
)

SEED_CONTRASTS_PATH = (
    V03_DIR
    / "rf_v03_seed_level_contrasts.csv"
)

ENSEMBLE_METRICS_PATH = (
    V03_DIR
    / "rf_v03_seed_ensemble_metrics.csv"
)

ENSEMBLE_PREDICTIONS_PATH = (
    V03_DIR
    / "rf_v03_seed_ensemble_validation_predictions.csv.gz"
)

TARGETS = [
    "critic_score",
    "audience_score",
    "score_gap",
    "absolute_gap",
]

FEATURE_SETS = [
    "all_enriched",
    "core_like_only",
    "core_plus_us_timing",
    "all_minus_us_timing",
    "all_minus_release_year",
    "all_minus_mpa",
    "all_minus_personnel_history",
    "all_minus_release_pattern",
]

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

BOOTSTRAP_REPS = 5000
BOOTSTRAP_SEED = 20261003


def sha256_file(path: Path) -> str:

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def row_bootstrap_mae(
    error_vectors,
    reps,
    seed,
    chunk_size=250,
):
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


def classify_stability(row):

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

    if (
        seed_fraction >= 0.80
        and film_low > 0
        and month_low > 0
    ):
        return "stable_positive"

    if (
        seed_fraction <= 0.20
        and film_high < 0
        and month_high < 0
    ):
        return "stable_negative"

    return "mixed_or_uncertain"


def main():

    print("=" * 78)
    print(
        "DMC RANDOM FOREST v0.3.1"
    )
    print(
        "RECOVERY / REPORTING HOTFIX"
    )
    print("=" * 78)

    required = [
        SEED_STABILITY_PATH,
        SEED_METRICS_PATH,
        SEED_CONTRASTS_PATH,
        ENSEMBLE_METRICS_PATH,
        ENSEMBLE_PREDICTIONS_PATH,
    ]

    for path in required:

        if not path.exists():

            raise FileNotFoundError(
                "Required completed v0.3 intermediate "
                f"artifact missing:\n{path}"
            )

    print()
    print(
        "All completed v0.3 intermediate files found."
    )

    print(
        "Random Forest refitting required: NO"
    )

    # -------------------------------------------------------------------------
    # Load seed-stability results
    # -------------------------------------------------------------------------

    seed_stability = pd.read_csv(
        SEED_STABILITY_PATH
    )

    expected_rows = (
        len(TARGETS)
        * len(CONTRAST_SPECS)
    )

    if len(seed_stability) != expected_rows:

        raise RuntimeError(
            "Unexpected seed-stability row count: "
            f"{len(seed_stability)}; "
            f"expected {expected_rows}."
        )

    if seed_stability.duplicated(
        [
            "target",
            "contrast",
        ]
    ).any():

        raise RuntimeError(
            "Duplicate target/contrast keys "
            "in seed stability table."
        )

    # -------------------------------------------------------------------------
    # Load saved validation seed-ensemble predictions
    # -------------------------------------------------------------------------

    predictions = pd.read_csv(
        ENSEMBLE_PREDICTIONS_PATH
    )

    required_prediction_cols = [
        "target",
        "feature_set",
        "actual",
        "seed_ensemble_prediction",
    ]

    missing = [
        c
        for c in required_prediction_cols
        if c not in predictions.columns
    ]

    if missing:

        raise KeyError(
            "Missing prediction columns: "
            + ", ".join(
                missing
            )
        )

    date_candidates = [
        "release_date_theaters",
        "rt_release_date_theaters_anchor",
    ]

    date_col = next(
        (
            c
            for c in date_candidates
            if c in predictions.columns
        ),
        None,
    )

    if date_col is None:

        raise RuntimeError(
            "No release-date column found in "
            "saved validation predictions."
        )

    predictions[
        date_col
    ] = pd.to_datetime(
        predictions[
            date_col
        ],
        errors="raise",
    )

    print()
    print(
        f"Validation date column: "
        f"{date_col}"
    )

    # -------------------------------------------------------------------------
    # Reconstruct exact bootstrap results
    # -------------------------------------------------------------------------

    bootstrap_rows = []

    print()
    print("=" * 78)
    print(
        "RECONSTRUCTING PAIRED VALIDATION BOOTSTRAPS"
    )
    print("=" * 78)

    for target_index, target in enumerate(
        TARGETS
    ):

        target_blocks = {}

        for feature_set in FEATURE_SETS:

            block = (
                predictions[
                    (
                        predictions[
                            "target"
                        ]
                        == target
                    )
                    & (
                        predictions[
                            "feature_set"
                        ]
                        == feature_set
                    )
                ]
                .reset_index(
                    drop=True
                )
            )

            if block.empty:

                raise RuntimeError(
                    f"Missing prediction block: "
                    f"{target} / {feature_set}"
                )

            target_blocks[
                feature_set
            ] = block

        reference = (
            target_blocks[
                "all_enriched"
            ]
        )

        n = len(
            reference
        )

        actual = (
            reference[
                "actual"
            ]
            .to_numpy(
                dtype=float
            )
        )

        month_keys = (
            reference[
                date_col
            ]
            .dt.to_period(
                "M"
            )
            .astype(str)
            .to_numpy()
        )

        error_vectors = {}

        for feature_set, block in (
            target_blocks.items()
        ):

            if len(block) != n:

                raise RuntimeError(
                    f"Validation row count mismatch: "
                    f"{target} / {feature_set}"
                )

            block_actual = (
                block[
                    "actual"
                ]
                .to_numpy(
                    dtype=float
                )
            )

            if not np.allclose(
                actual,
                block_actual,
                atol=1e-12,
                rtol=0,
            ):

                raise RuntimeError(
                    f"Actual-target alignment mismatch: "
                    f"{target} / {feature_set}"
                )

            pred = (
                block[
                    "seed_ensemble_prediction"
                ]
                .to_numpy(
                    dtype=float
                )
            )

            error_vectors[
                feature_set
            ] = np.abs(
                actual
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

            film_low, film_high = (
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

            record = {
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
                        film_low
                    ),

                "film_bootstrap_ci_high":
                    float(
                        film_high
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

            bootstrap_rows.append(
                record
            )

            print(
                f"  {contrast:38s} "
                f"point={point:+.4f} "
                f"film95=[{film_low:+.4f}, {film_high:+.4f}] "
                f"month95=[{month_low:+.4f}, {month_high:+.4f}]"
            )

    bootstrap_summary = pd.DataFrame(
        bootstrap_rows
    )

    # SAVE BEFORE COMBINING.
    bootstrap_summary.to_csv(
        V03_DIR
        / "rf_v03_bootstrap_contrast_intervals.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Validate target/contrast keys
    # -------------------------------------------------------------------------

    stability_keys = set(
        zip(
            seed_stability[
                "target"
            ],
            seed_stability[
                "contrast"
            ],
        )
    )

    bootstrap_keys = set(
        zip(
            bootstrap_summary[
                "target"
            ],
            bootstrap_summary[
                "contrast"
            ],
        )
    )

    if stability_keys != bootstrap_keys:

        missing_from_bootstrap = (
            stability_keys
            - bootstrap_keys
        )

        missing_from_stability = (
            bootstrap_keys
            - stability_keys
        )

        raise RuntimeError(
            "Target/contrast key mismatch.\n"
            f"Missing from bootstrap: "
            f"{missing_from_bootstrap}\n"
            f"Missing from stability: "
            f"{missing_from_stability}"
        )

    # -------------------------------------------------------------------------
    # Manual one-to-one combination.
    #
    # This intentionally avoids pandas.DataFrame.merge(), which was the only
    # operation that failed in v0.3 after all modeling/bootstrap work completed.
    # -------------------------------------------------------------------------

    bootstrap_lookup = {}

    for row in (
        bootstrap_summary
        .to_dict(
            orient="records"
        )
    ):

        key = (
            row[
                "target"
            ],
            row[
                "contrast"
            ],
        )

        bootstrap_lookup[
            key
        ] = row

    combined_records = []

    for seed_row in (
        seed_stability
        .to_dict(
            orient="records"
        )
    ):

        key = (
            seed_row[
                "target"
            ],
            seed_row[
                "contrast"
            ],
        )

        boot_row = (
            bootstrap_lookup[
                key
            ]
        )

        combined = dict(
            seed_row
        )

        for k, v in (
            boot_row.items()
        ):

            if k not in {
                "target",
                "contrast",
            }:

                combined[
                    k
                ] = v

        combined_records.append(
            combined
        )

    final_stability = pd.DataFrame(
        combined_records
    )

    if len(final_stability) != expected_rows:

        raise RuntimeError(
            "Combined table has unexpected "
            f"row count: {len(final_stability)}"
        )

    final_stability[
        "stability_class"
    ] = final_stability.apply(
        classify_stability,
        axis=1,
    )

    final_stability.to_csv(
        V03_DIR
        / "rf_v03_bootstrap_stability_results.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Compact thesis-facing table
    # -------------------------------------------------------------------------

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
        V03_DIR
        / "rf_v03_compact_stability_table.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------

    class_counts = (
        final_stability[
            "stability_class"
        ]
        .value_counts()
        .to_dict()
    )

    summary = {
        "version":
            "rf_four_targets_70_20_10_v0.3.1",

        "analysis_version":
            "v0.3",

        "hotfix_scope":
            (
                "reporting-only recovery after "
                "pandas merge failure"
            ),

        "random_forest_models_refit":
            False,

        "hyperparameters_changed":
            False,

        "feature_sets_changed":
            False,

        "validation_predictions_changed":
            False,

        "bootstrap_design_changed":
            False,

        "test_set_scored":
            False,

        "test_predictions_generated":
            False,

        "bootstrap_reps":
            BOOTSTRAP_REPS,

        "seed_stability_sha256":
            sha256_file(
                SEED_STABILITY_PATH
            ),

        "seed_metrics_sha256":
            sha256_file(
                SEED_METRICS_PATH
            ),

        "seed_contrasts_sha256":
            sha256_file(
                SEED_CONTRASTS_PATH
            ),

        "ensemble_metrics_sha256":
            sha256_file(
                ENSEMBLE_METRICS_PATH
            ),

        "ensemble_predictions_sha256":
            sha256_file(
                ENSEMBLE_PREDICTIONS_PATH
            ),

        "stability_class_counts":
            {
                str(k): int(v)
                for k, v
                in class_counts.items()
            },

        "results":
            compact.to_dict(
                orient="records"
            ),
    }

    (
        V03_DIR
        / "rf_v03_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    (
        V03_DIR
        / "rf_v031_recovery_audit.json"
    ).write_text(
        json.dumps(
            {
                "status":
                    "PASS",

                "reason":
                    (
                        "Original v0.3 completed all "
                        "model fits and bootstraps but "
                        "failed during final pandas merge."
                    ),

                "recovery_method":
                    (
                        "Reconstructed bootstrap intervals "
                        "from saved seed-ensemble validation "
                        "predictions and combined results "
                        "using explicit one-to-one key lookup."
                    ),

                "models_refit":
                    0,

                "test_rows_scored":
                    0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # Closeout
    # -------------------------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "PASS — RANDOM FOREST v0.3.1 RECOVERY COMPLETE"
    )
    print("=" * 78)

    print()
    print(
        "Random Forest models refit: 0"
    )

    print(
        "Hyperparameters changed: NO"
    )

    print(
        "Feature definitions changed: NO"
    )

    print(
        "Final 10% test rescored: NO"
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

    print(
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
        .to_string(
            index=False
        )
    )

    print()
    print(
        f"Completed reports:\n  "
        f"{V03_DIR}"
    )


if __name__ == "__main__":
    main()
