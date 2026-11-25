#!/usr/bin/env python
"""
RF v0.1 row-level distribution reconstruction.

Run from the DMC thesis repository root.

Produces:
- validation/test predictions for all four RF v0.1 targets
- actual-score SD
- prediction SD
- residual SD
- absolute-error SD
- basic matplotlib histograms for predictions, residuals, and absolute errors

This is needed because aggregate MAE/RMSE/R2 values alone are insufficient
to recover exact row-level distributions or residual standard deviations.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA = Path("data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet")
OUT = Path("reports/rf_v01_row_level_distributions")
OUT.mkdir(parents=True, exist_ok=True)

DATE_COL = "release_date_theaters"
SEED = 163
N_ESTIMATORS = 600

CATEGORICAL = ["mpa_rating_group", "tmdb_release_pattern", "language_base"]

FEATURES = [
    "release_year","runtime_minutes","genre_count","language_english","language_missing",
    "director_count","writer_count","principal_cast_count","release_month_sin","release_month_cos",
    "genre_action","genre_adventure","genre_animation","genre_anime","genre_biography","genre_comedy",
    "genre_crime","genre_documentary","genre_drama","genre_fantasy","genre_history","genre_holiday",
    "genre_horror","genre_kids_family","genre_lgbtq","genre_music","genre_musical","genre_mystery_thriller",
    "genre_romance","genre_sci_fi","genre_sports","genre_sports_fitness","genre_war","genre_western",
    "rating_contents_count","rating_content_violence","rating_content_language","rating_content_sexual",
    "rating_content_nudity","rating_content_substance","rating_content_frightening","rating_content_thematic",
    "rating_content_peril","director_prior_corpus_films_mean","director_prior_corpus_films_max",
    "director_share_with_prior_corpus_film","director_age_mean_years","director_age_known_share",
    "writer_prior_corpus_films_mean","writer_prior_corpus_films_max","writer_share_with_prior_corpus_film",
    "writer_age_mean_years","writer_age_known_share","principal_cast_prior_corpus_films_mean",
    "principal_cast_prior_corpus_films_max","principal_cast_share_with_prior_corpus_film",
    "principal_cast_age_mean_years","principal_cast_age_known_share",
    "us_theatrical_release_day_of_year_sin","us_theatrical_release_day_of_year_cos",
    "mpa_rating_group","tmdb_release_pattern","language_base",
]

SPECS = {
    "critic_score": dict(max_depth=None, min_samples_leaf=5, max_features=0.5),
    "audience_score": dict(max_depth=12, min_samples_leaf=5, max_features=0.5),
    "score_gap": dict(max_depth=None, min_samples_leaf=5, max_features=0.5),
    "absolute_gap": dict(max_depth=12, min_samples_leaf=5, max_features="sqrt"),
}

def add_targets(df):
    df = df.copy()
    if "score_gap" not in df.columns:
        df["score_gap"] = pd.to_numeric(df["audience_score"], errors="coerce") - pd.to_numeric(df["critic_score"], errors="coerce")
    if "absolute_gap" not in df.columns:
        df["absolute_gap"] = np.abs(pd.to_numeric(df["score_gap"], errors="coerce"))
    return df

def split_v01(df):
    # Reproduce exact 70/20/10 row counts after chronological ordering.
    d = df.sort_values(DATE_COL, kind="mergesort").reset_index(drop=False).rename(columns={"index": "source_index"})
    if len(d) != 13180:
        raise RuntimeError(f"Expected 13,180 films, found {len(d):,}.")
    train = d.iloc[:9226].copy()
    val = d.iloc[9226:9226+2642].copy()
    test = d.iloc[9226+2642:].copy()
    return train, val, test

def build_model(spec):
    nums = [c for c in FEATURES if c not in CATEGORICAL]
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), nums),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])
    rf = RandomForestRegressor(
        n_estimators=600,
        criterion="squared_error",
        max_depth=spec["max_depth"],
        min_samples_leaf=spec["min_samples_leaf"],
        max_features=spec["max_features"],
        bootstrap=True,
        random_state=163,
        n_jobs=-1,
    )
    return Pipeline([("preprocess", prep), ("rf", rf)])

def metric_row(target, split_name, y, pred):
    residual = y - pred
    abs_error = np.abs(residual)
    return {
        "target": target,
        "split": split_name,
        "n": len(y),
        "mae": mean_absolute_error(y, pred),
        "rmse": mean_squared_error(y, pred) ** 0.5,
        "median_ae": median_absolute_error(y, pred),
        "r2": r2_score(y, pred),
        "actual_sd": np.std(y, ddof=1),
        "prediction_sd": np.std(pred, ddof=1),
        "residual_sd": np.std(residual, ddof=1),
        "absolute_error_sd": np.std(abs_error, ddof=1),
        "residual_mean": np.mean(residual),
    }

def histogram(values, title, xlabel, path):
    fig, ax = plt.subplots(figsize=(7,5))
    ax.hist(values, bins=30, edgecolor="black")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Film count")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

df = pd.read_parquet(DATA)
df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
if df[DATE_COL].isna().any():
    raise RuntimeError("Missing/unparseable theatrical dates detected.")
df = add_targets(df)

train, val, test = split_v01(df)

summary = []
prediction_rows = []

for target, spec in SPECS.items():
    tr = train[train[target].notna()].copy()
    model = build_model(spec)
    model.fit(tr[FEATURES], tr[target].astype(float))

    for split_name, part in [("validation", val), ("test", test)]:
        part = part[part[target].notna()].copy()
        y = part[target].astype(float).to_numpy()
        pred = model.predict(part[FEATURES])
        residual = y - pred
        abs_error = np.abs(residual)

        summary.append(metric_row(target, split_name, y, pred))

        prediction_rows.append(pd.DataFrame({
            "source_index": part["source_index"].to_numpy(),
            "release_date_theaters": part[DATE_COL].dt.strftime("%Y-%m-%d").to_numpy(),
            "target": target,
            "split": split_name,
            "actual": y,
            "prediction": pred,
            "residual": residual,
            "absolute_error": abs_error,
        }))

        histogram(
            pred,
            f"RF v0.1 {target} — {split_name.title()} Prediction Distribution",
            "Predicted value",
            OUT / f"{target}_{split_name}_prediction_distribution.png",
        )
        histogram(
            residual,
            f"RF v0.1 {target} — {split_name.title()} Residual Distribution",
            "Residual (actual - predicted)",
            OUT / f"{target}_{split_name}_residual_distribution.png",
        )
        histogram(
            abs_error,
            f"RF v0.1 {target} — {split_name.title()} Absolute Error Distribution",
            "Absolute error",
            OUT / f"{target}_{split_name}_absolute_error_distribution.png",
        )

summary_df = pd.DataFrame(summary)
pred_df = pd.concat(prediction_rows, ignore_index=True)

summary_df.to_csv(OUT / "rf_v01_distribution_standard_deviations.csv", index=False)
pred_df.to_csv(OUT / "rf_v01_row_level_predictions.csv", index=False)

lines = ["RF v0.1 ROW-LEVEL DISTRIBUTION AND STANDARD DEVIATION SUMMARY", "="*66]
for _, r in summary_df.iterrows():
    lines += [
        "",
        f"{r['target']} — {r['split']}",
        f"N: {int(r['n'])}",
        f"MAE: {r['mae']:.6f}",
        f"RMSE: {r['rmse']:.6f}",
        f"Median AE: {r['median_ae']:.6f}",
        f"R2: {r['r2']:.6f}",
        f"Actual-score SD: {r['actual_sd']:.6f}",
        f"Prediction SD: {r['prediction_sd']:.6f}",
        f"Residual SD: {r['residual_sd']:.6f}",
        f"Absolute-error SD: {r['absolute_error_sd']:.6f}",
        f"Residual mean: {r['residual_mean']:.6f}",
    ]

(OUT / "rf_v01_distribution_standard_deviations.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
print(f"\nPASS — outputs written to {OUT}")
