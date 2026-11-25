#!/usr/bin/env python3
"""DMC Chapter 2.6 v0.1 — retrospective TMDb/OMDb plot sentiment.

Pure lexical scoring for all 13,180 canonical film IDs (13,169 texts), followed
by an entirely separate train/validation-only, frozen-TF-IDF residual correction.
Never uses test labels or alters prior thesis artifacts. No raw text in exports.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGETS = ["critic_score", "audience_score", "signed_gap_audience_minus_critic", "absolute_gap"]
BASE_OUTPUTS = ["selected_train_oof_predictions.csv", "validation_predictions.csv", "validation_metrics.csv", "selected_configs.csv"]
DESCRIPTIVE_FEATURES = ["tb_polarity", "tb_subjectivity", "vd_compound", "vd_pos", "vd_neu", "vd_neg"]


def require(ok: bool, message: str):
    if not ok:
        raise ValueError(message)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize(text: str) -> str:
    return " ".join(html.unescape(text).split())


def label_textblob(v: float) -> str:
    return "positive" if v > 0.05 else "negative" if v < -0.05 else "neutral"


def label_vader(v: float) -> str:
    return "positive" if v >= 0.05 else "negative" if v <= -0.05 else "neutral"


def scorer_instances():
    try:
        from textblob import TextBlob
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError as e:
        raise RuntimeError("TextBlob and vaderSentiment are required in your Windows environment. Run: python -m pip install -r requirements.txt") from e
    return TextBlob, SentimentIntensityAnalyzer()


def check_text_corpus(frame: pd.DataFrame, expected: dict[str, int]):
    need = {"film_id", "split", "description_text", "has_text", "description_source", "description_sha256", "description_words"}
    require(need.issubset(frame.columns), f"Plot corpus missing columns: {sorted(need - set(frame.columns))}")
    require(len(frame) == expected["canonical_films"], "Canonical film count mismatch")
    require(frame.film_id.notna().all() and frame.film_id.is_unique, "Missing/duplicate film_id")
    require(frame.split.value_counts().to_dict() == {x: expected[x] for x in ("train", "validation", "test")}, "Frozen splits do not match")
    has = frame.has_text.fillna(False).astype(bool)
    require(int(has.sum()) == expected["with_text"], "Selected-description count changed")
    require(int((frame.description_source == "tmdb_overview").sum()) == expected["tmdb"], "TMDb count changed")
    require(int((frame.description_source == "omdb_plot").sum()) == expected["omdb"], "OMDb count changed")
    for r in frame.loc[has, ["film_id", "description_text", "description_sha256", "description_words"]].itertuples(index=False):
        require(isinstance(r.description_text, str) and bool(r.description_text.strip()), f"Missing selected text: {r.film_id}")
        clean_original = " ".join(r.description_text.split())
        require(hashlib.sha256(clean_original.encode("utf-8")).hexdigest() == r.description_sha256,
                f"Selected plot text hash changed for film {r.film_id}")
        require(len(clean_original.split()) == int(r.description_words), f"Plot word count changed for {r.film_id}")
    require(frame.loc[~has, "description_text"].isna().all(), "Unselected plot text unexpectedly present")


def score_plots(corpus: pd.DataFrame, tb_class: Any, vader: Any) -> pd.DataFrame:
    """Only sentiment features, never targets or raw text. One row per film."""
    records = []
    for row in corpus.itertuples(index=False):
        has = bool(row.has_text)
        r = {"film_id": str(row.film_id), "split": row.split, "description_source": row.description_source if has else "missing",
             "has_text": has, "plot_words": int(row.description_words) if has else 0,
             "description_sha256": row.description_sha256 if has else None,
             "historically_prerelease_verified": False}
        if has:
            clean = normalize(row.description_text)
            tb = tb_class(clean).sentiment
            vd = vader.polarity_scores(clean)
            vals = [float(tb.polarity), float(tb.subjectivity), float(vd["compound"]), float(vd["pos"]), float(vd["neu"]), float(vd["neg"])]
            require(all(np.isfinite(vals)), f"Nonfinite lexical score for {row.film_id}")
            require(all(-1 <= v <= 1 for v in (vals[0], vals[2])) and all(0 <= v <= 1 for v in (vals[1], *vals[3:])),
                    f"Out-of-range lexical scores for {row.film_id}")
            r.update(dict(zip(DESCRIPTIVE_FEATURES, vals)))
            r["tb_label"] = label_textblob(vals[0]); r["vd_label"] = label_vader(vals[2])
            r["lexical_label_agreement"] = r["tb_label"] == r["vd_label"]
        else:
            for col in DESCRIPTIVE_FEATURES: r[col] = np.nan
            r.update({"tb_label": "unscored", "vd_label": "unscored", "lexical_label_agreement": None})
        records.append(r)
    return pd.DataFrame(records).sort_values("film_id").reset_index(drop=True)


def load_inputs(root: Path, cfg: dict):
    corpus_path = root / cfg["corpus_path"]
    target_path = root / cfg["targets_path"]
    for p, h in ((corpus_path, cfg["corpus_sha256"]), (target_path, cfg["targets_sha256"])):
        require(p.is_file(), f"Missing file: {p}")
        require(digest(p) == h, f"Frozen file hash changed; not proceeding: {p}")
    # Strictly preserve phase-0.2 film ID linkage and source string selection.
    corpus = pd.read_parquet(corpus_path)
    check_text_corpus(corpus, cfg["expected"])
    targets = pd.read_parquet(target_path)
    need = {"film_id", "split", *TARGETS}
    require(need.issubset(targets.columns), "Frozen target table missing required columns")
    require(targets.film_id.is_unique and len(targets) == cfg["expected"]["canonical_films"], "Target film keys changed")
    require(set(corpus.film_id) == set(targets.film_id), "Corpus/target identity parity failed")
    # Only validate split membership on test; never compute an outcome metric there.
    require(dict(zip(targets.film_id, targets.split)) == dict(zip(corpus.film_id, corpus.split)), "Frozen target split disagreement")
    # Do not even perform QA arithmetic on test outcomes: mask them immediately.
    targets = targets.copy()
    targets.loc[targets.split.eq("test"), TARGETS] = np.nan
    development = targets.loc[targets.split.isin(("train", "validation")), TARGETS]
    require(np.isfinite(development.to_numpy(dtype=float)).all(), "Missing train/validation four-target labels")
    require(np.allclose(development["audience_score"] - development["critic_score"], development["signed_gap_audience_minus_critic"], atol=1e-8), "Signed gap parity failed")
    require(np.allclose(np.abs(development["signed_gap_audience_minus_critic"]), development["absolute_gap"], atol=1e-8), "Absolute gap parity failed")
    require(targets.loc[targets.split.eq("test"), TARGETS].isna().all().all(), "Test targets not quarantined")
    return corpus, targets


def check_v04_outputs(root: Path, cfg: dict):
    directory = root / cfg["v04_dir"]
    path = directory / "report.json"
    require(path.is_file(), f"Frozen TF-IDF v0.4 report missing: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    require(report.get("status") == cfg["v04_status"], "Frozen TF-IDF v0.4 status is not PASS")
    require(report.get("test_transform_or_prediction_performed") is False, "Prior v0.4 test quarantine broken")
    require(report.get("input_hashes", {}).get("corpus") == cfg["corpus_sha256"], "TF-IDF v0.4 corpus reference differs")
    require(report.get("input_hashes", {}).get("targets") == cfg["targets_sha256"], "TF-IDF v0.4 target reference differs")
    files = {}
    for filename in BASE_OUTPUTS:
        path = directory / filename
        require(path.is_file(), f"Missing TF-IDF v0.4 output: {path}")
        require(digest(path) == report["output_sha256"][filename], f"TF-IDF v0.4 output changed: {filename}")
        files[filename] = pd.read_csv(path, dtype={"film_id": str})
    cfgs = files["selected_configs.csv"]
    require(set(cfgs.target) == set(TARGETS), "TF-IDF selected target configurations changed")
    # For this exact frozen corpus all four selected models were char_wb 3–5 alpha=10.
    require((cfgs.representation == "char_wb_3to5").all() and np.allclose(cfgs.alpha, 10),
            "Unexpected TF-IDF v0.4 selected specification. New comparison needs review.")
    return files, report


def validate_frozen_predictions(frame: pd.DataFrame, preds: dict, scores_file: pd.DataFrame, expected: dict):
    train_ids = set(frame.loc[frame.split == "train", "film_id"])
    val_ids = set(frame.loc[frame.split == "validation", "film_id"])
    test_ids = set(frame.loc[frame.split == "test", "film_id"])
    for name, ids, required_cols in (
        ("selected_train_oof_predictions.csv", train_ids, [f"pred_{t}" for t in TARGETS]),
        ("validation_predictions.csv", val_ids, [f"pred_selected_{t}" for t in TARGETS])):
        d = preds[name]
        require(d.film_id.is_unique and set(d.film_id) == ids, f"Frozen predictions film IDs changed in {name}")
        require(test_ids.isdisjoint(d.film_id), "Final test film appeared in frozen TF-IDF predictions")
        require(all(c in d.columns for c in required_cols), f"Frozen prediction columns missing: {name}")
        require(np.isfinite(d[required_cols].to_numpy(dtype=float)).all(), f"Nonfinite baseline predictions: {name}")
    require(len(train_ids) == expected["train"] and len(val_ids) == expected["validation"] and len(test_ids) == expected["test"], "Split membership mismatch")
    ref = scores_file.loc[scores_file.model.eq("selected_ridge")]
    require(set(ref.target) == set(TARGETS), "Selected Ridge v0.4 metrics missing")
    # Recompute frozen baseline to defend against wrong joins or mistaken validation cohorts.
    d = frame.loc[frame.split == "validation", ["film_id", *TARGETS]].merge(
        preds["validation_predictions.csv"], on="film_id", validate="one_to_one")
    for row in ref.itertuples(index=False):
        y = d[row.target].to_numpy(float)
        p = d[f"pred_selected_{row.target}"].to_numpy(float)
        require(abs(mean_absolute_error(y, p) - float(row.mae)) < 2e-5, f"Frozen MAE did not reconcile for {row.target}")
        require(abs(r2_score(y, p) - float(row.r2)) < 2e-5, f"Frozen R2 did not reconcile for {row.target}")


def design_features(data: pd.DataFrame, model_cols: list[str]) -> np.ndarray:
    result = []
    for col in model_cols:
        if col == "log_plot_words":
            vec = np.log1p(data.plot_words.to_numpy(float))
        else:
            vec = data[col].fillna(0.0).to_numpy(float)
        result.append(vec)
    # Explicit missing-text indicator permits an unscored synopsis to differ from a true zero.
    result.append((~data.has_text.astype(bool)).to_numpy(float))
    return np.column_stack(result)


def bootstrap_delta_mae(y: np.ndarray, baseline: np.ndarray, candidate: np.ndarray, n_reps: int, seed: int):
    # Positive delta means improvement, paired on identical films.
    per_film = np.abs(y - baseline) - np.abs(y - candidate)
    rng = np.random.default_rng(seed)
    b = np.empty(n_reps, dtype=float)
    for i in range(n_reps):
        b[i] = per_film[rng.integers(0, len(per_film), size=len(per_film))].mean()
    return float(per_film.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))


def incremental_analysis(scored: pd.DataFrame, targets: pd.DataFrame, frozen: dict, cfg: dict):
    # Enforce train+validation only, precluding any test outcome access.
    train_oof = frozen["selected_train_oof_predictions.csv"]
    val_preds = frozen["validation_predictions.csv"]
    tr = scored.loc[scored.split.eq("train")].merge(
        targets.loc[targets.split.eq("train"), ["film_id", *TARGETS]], on="film_id", validate="one_to_one")
    tr = tr.merge(train_oof, on="film_id", validate="one_to_one").sort_values("film_id").reset_index(drop=True)
    va = scored.loc[scored.split.eq("validation")].merge(
        targets.loc[targets.split.eq("validation"), ["film_id", *TARGETS]], on="film_id", validate="one_to_one")
    va = va.merge(val_preds, on="film_id", validate="one_to_one").sort_values("film_id").reset_index(drop=True)
    require(len(tr) == cfg["expected"]["train"] and len(va) == cfg["expected"]["validation"], "Train/validation join dropped films")
    text_missing_tr = int((~tr.has_text.astype(bool)).sum())
    text_missing_va = int((~va.has_text.astype(bool)).sum())
    rows = []
    output_preds = {"film_id": va.film_id.to_numpy()}
    for target_i, target in enumerate(TARGETS):
        ytr = tr[target].to_numpy(float)
        yval = va[target].to_numpy(float)
        oof = tr[f"pred_{target}"].to_numpy(float)
        base = va[f"pred_selected_{target}"].to_numpy(float)
        output_preds[f"baseline_{target}"] = base
        baseline = {"mae": float(mean_absolute_error(yval, base)), "rmse": float(np.sqrt(mean_squared_error(yval, base))), "r2": float(r2_score(yval, base))}
        # All variants prespecified; no validation-driven selection or promotion.
        for model_i, (model_name, cols) in enumerate(cfg["residual_correction"]["models"].items()):
            xtrain = design_features(tr, cols)
            xval = design_features(va, cols)
            estimator = make_pipeline(StandardScaler(), Ridge(alpha=float(cfg["residual_correction"]["alpha"])))
            estimator.fit(xtrain, ytr-oof)
            corrected = base+estimator.predict(xval)
            output_preds[f"{model_name}_{target}"] = corrected
            delta, lower, upper = bootstrap_delta_mae(yval, base, corrected,
                cfg["residual_correction"]["bootstrap_reps"],
                cfg["residual_correction"]["seed"]+target_i*100+model_i)
            mae = float(mean_absolute_error(yval, corrected))
            r2 = float(r2_score(yval, corrected))
            complete = va.has_text.to_numpy(dtype=bool)
            rows.append({"target": target, "model": model_name,
                "n_train": len(tr), "n_validation": len(va), "n_validation_with_text": int(complete.sum()),
                "baseline_mae": baseline["mae"], "candidate_mae": mae, "delta_mae_positive_is_better": delta,
                "delta_mae_ci95_low": lower, "delta_mae_ci95_high": upper,
                "baseline_r2": baseline["r2"], "candidate_r2": r2, "delta_r2": r2-baseline["r2"],
                "complete_case_baseline_mae": float(mean_absolute_error(yval[complete], base[complete])),
                "complete_case_candidate_mae": float(mean_absolute_error(yval[complete], corrected[complete])),
                "alpha_fixed": cfg["residual_correction"]["alpha"]})
    require(set(output_preds["film_id"]).isdisjoint(set(scored.loc[scored.split.eq("test"),"film_id"])),
            "Test film in validation-only correction output")
    return pd.DataFrame(rows), pd.DataFrame(output_preds), {"train_missing_text":text_missing_tr,"validation_missing_text":text_missing_va}


def standalone_validation_analysis(scored: pd.DataFrame, targets: pd.DataFrame, cfg: dict):
    """Fixed family regressions using sentiments alone: train fit, validation eval."""
    tr = scored.loc[scored.split.eq("train")].merge(
        targets.loc[targets.split.eq("train"), ["film_id", *TARGETS]], on="film_id", validate="one_to_one")
    va = scored.loc[scored.split.eq("validation")].merge(
        targets.loc[targets.split.eq("validation"), ["film_id", *TARGETS]], on="film_id", validate="one_to_one")
    require(len(tr)==cfg["expected"]["train"] and len(va)==cfg["expected"]["validation"], "Sentiment-only model join mismatch")
    rows=[]
    for target in TARGETS:
        ytr=tr[target].to_numpy(float)
        yval=va[target].to_numpy(float)
        mean_pred=np.full(len(va),ytr.mean(),dtype=float)
        for name,cols in cfg["residual_correction"]["models"].items():
            reg=make_pipeline(StandardScaler(),Ridge(alpha=float(cfg["residual_correction"]["alpha"])))
            reg.fit(design_features(tr,cols),ytr)
            pred=reg.predict(design_features(va,cols))
            rows.append({"target":target,"model":name,"train_n":len(tr),"validation_n":len(va),
                         "constant_train_mean_mae":float(mean_absolute_error(yval,mean_pred)),
                         "sentiment_only_mae":float(mean_absolute_error(yval,pred)),
                         "constant_train_mean_r2":float(r2_score(yval,mean_pred)),
                         "sentiment_only_r2":float(r2_score(yval,pred))})
    return pd.DataFrame(rows)


def marginal_associations(scored: pd.DataFrame, targets: pd.DataFrame):
    """Unadjusted correlations in training and validation, NEVER final test."""
    rows=[]
    for split in ("train","validation"):
        x=scored.loc[scored.split.eq(split) & scored.has_text].merge(
            targets.loc[targets.split.eq(split),["film_id",*TARGETS]],on="film_id",validate="one_to_one")
        for target in TARGETS:
            for feature in ("tb_polarity","tb_subjectivity","vd_compound"):
                rows.append({"split":split,"target":target,"lexical_feature":feature,"n_films":len(x),
                    "pearson_r":float(x[[feature,target]].corr(method="pearson").iloc[0,1]),
                    "spearman_r":float(x[[feature,target]].corr(method="spearman").iloc[0,1])})
    return pd.DataFrame(rows)


def summarize(scored: pd.DataFrame, comparisons: pd.DataFrame, cfg: dict, extra: dict) -> str:
    with_text = scored.loc[scored.has_text]
    total = len(with_text)
    bt = with_text.tb_label.value_counts(normalize=True).reindex(["negative", "neutral", "positive"], fill_value=0)
    vd = with_text.vd_label.value_counts(normalize=True).reindex(["negative", "neutral", "positive"], fill_value=0)
    agreement = with_text.lexical_label_agreement.mean()
    corr = with_text[["tb_polarity", "vd_compound"]].corr().iloc[0, 1]
    f = ["DMC CHAPTER 2.6 — TMDb/OMDb PLOT-DESCRIPTION SENTIMENT v0.1",
         "STATUS: PASS_EXPLORATORY_RETROSPECTIVE_PLOT_SENTIMENT",
         f"Canonical film IDs: {len(scored):,}; scored descriptions: {total:,}; held/missing: {len(scored)-total}",
         f"Sources: TMDb={int((scored.description_source=='tmdb_overview').sum()):,}, OMDb={int((scored.description_source=='omdb_plot').sum()):,}",
         "TEXTBLOB plot lexical labels: "+", ".join(f"{k} {100*v:.2f}%" for k,v in bt.items()),
         "VADER plot lexical labels: "+", ".join(f"{k} {100*v:.2f}%" for k,v in vd.items()),
         f"Exact lexical-label agreement: {agreement*100:.2f}% (NOT human accuracy)",
         f"TextBlob polarity vs VADER compound Pearson correlation: {corr:.4f}",
         "Prior TEXT experiment: selected TF-IDF char_wb(3–5), Ridge alpha=10. Frozen predictions reused exactly.",
         "New exploratory experiment: fixed alpha=100 residual correction trained on TF-IDF TRAIN-only OOF residuals.",
         f"Train={cfg['expected']['train']:,} (missing plots {extra['train_missing_text']}); validation={cfg['expected']['validation']:,} (missing plots {extra['validation_missing_text']}).",
         "Final-test outcome metrics and predictions: NONE. Descriptive scoring of plot text may include test films; test labels are never used.",
         "No model was selected by validation. Earlier validation cohort was already inspected; these are post-selection exploratory contrasts.",
         "",
         "VALIDATION MAE/R2 (baseline vs fixed residual corrections; positive delta MAE is favorable)",
         comparisons[["target", "model", "baseline_mae", "candidate_mae", "delta_mae_positive_is_better", "delta_mae_ci95_low", "delta_mae_ci95_high", "baseline_r2", "candidate_r2"]].to_string(index=False, float_format=lambda v:f"{v:.5f}"),
         "",
         "WARNINGS:",
         "* Plot negativity can describe fictional events (murder, danger) instead of a negative opinion about the film.",
         "* All cached TMDb/OMDb descriptions are retrospective and NOT verified as available before release.",
         "* TextBlob/VADER are lexicon methods, not human-validated measures of plot mood or film quality.",
         "* Film-level comparison is observational; lexical positivity does not cause reception.",
         "* Source composition is 13,161 TMDb and only 8 OMDb; source differences are not meaningfully estimable.",
         "* 95% paired film bootstrap intervals are conditional on this already-explored validation sample, not independent confirmation.",
         "* Do not compare this lexical label agreement to the earlier 60.56% critic-review tool agreement as a controlled comparison: input texts differ.",
         "* No prior data, models, tests, or frozen historical results were modified.",""]
    return "\n".join(f)


def plot_figures(scored: pd.DataFrame, comparisons: pd.DataFrame, standalone: pd.DataFrame, correlations: pd.DataFrame, output: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = output / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    data = scored.loc[scored.has_text]
    order = ["negative", "neutral", "positive"]
    for method, name in [("tb_label","textblob"), ("vd_label","vader")]:
        values = data[method].value_counts(normalize=True).reindex(order, fill_value=0)*100
        fig,ax=plt.subplots(figsize=(7.8,4.8))
        ax.bar(order,values.to_numpy());ax.set_ylabel("Descriptions (%)")
        ax.set_title(f"Plot-description lexical labels — {name.title()}")
        for i,v in enumerate(values):ax.text(i,v+0.4,f"{v:.1f}%",ha="center")
        fig.tight_layout();fig.savefig(folder/f"01_{name}_plot_label_distribution.png",dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.8,5))
    ax.hexbin(data.tb_polarity,data.vd_compound,gridsize=38,mincnt=1)
    ax.set(xlabel="TextBlob polarity",ylabel="VADER compound",title="Agreement of two lexical scores across plot descriptions")
    fig.tight_layout();fig.savefig(folder/"02_plot_sentiment_score_hexbin.png",dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.4,5))
    all_avgs = comparisons.groupby("model",sort=False)["delta_mae_positive_is_better"].mean()
    ax.barh(all_avgs.index,all_avgs.to_numpy());ax.axvline(0,color="black",linewidth=.7)
    ax.set(xlabel="Mean change in validation MAE across four targets (points; + improves)",title="Fixed sentiment residual corrections vs frozen TF-IDF")
    fig.tight_layout();fig.savefig(folder/"03_mean_incremental_mae_by_method.png",dpi=200);plt.close(fig)
    for model in ["both_tools"]:
        part=comparisons.loc[comparisons.model.eq(model)].set_index("target").reindex(TARGETS)
        fig,ax=plt.subplots(figsize=(9,5))
        x=np.arange(len(TARGETS));width=.37
        ax.bar(x-width/2,part.baseline_r2.to_numpy(),width,label="TF-IDF baseline")
        ax.bar(x+width/2,part.candidate_r2.to_numpy(),width,label="TF-IDF + plot sentiment")
        ax.axhline(0,color="black",linewidth=.6);ax.set_xticks(x,["Critic","Audience","Signed gap","Absolute gap"])
        ax.set(ylabel="Validation R²",title="Additional descriptive fit from plot sentiment (not new final-test evidence)")
        ax.legend();fig.tight_layout();fig.savefig(folder/"04_validation_r2_tfidf_vs_sentiment.png",dpi=200);plt.close(fig)
    # Standalone sentiment-only model versus the frozen plot TF-IDF baseline.
    one=standalone.loc[standalone.model.eq("both_tools")].set_index("target").reindex(TARGETS)
    former=comparisons.loc[comparisons.model.eq("both_tools")].set_index("target").reindex(TARGETS)
    fig,ax=plt.subplots(figsize=(9,5))
    x=np.arange(len(TARGETS));width=.37
    ax.bar(x-width/2,one.sentiment_only_r2.to_numpy(),width,label="Plot sentiment alone")
    ax.bar(x+width/2,former.baseline_r2.to_numpy(),width,label="Frozen plot TF-IDF")
    ax.axhline(0,color="black",linewidth=.6);ax.set_xticks(x,["Critic","Audience","Signed gap","Absolute gap"])
    ax.set(ylabel="Validation R²",title="What can lexical plot tone explain by itself?")
    ax.legend();fig.tight_layout();fig.savefig(folder/"06_standalone_sentiment_vs_tfidf.png",dpi=200);plt.close(fig)
    # Description polarity versus reception in already-inspected validation cohort.
    cr=correlations.loc[correlations.split.eq("validation") & correlations.lexical_feature.isin(["tb_polarity","vd_compound"])]
    text=cr.loc[cr.lexical_feature.eq("tb_polarity")].set_index("target").reindex(TARGETS)
    vader=cr.loc[cr.lexical_feature.eq("vd_compound")].set_index("target").reindex(TARGETS)
    fig,ax=plt.subplots(figsize=(9,5))
    ax.bar(x-width/2,text.spearman_r.to_numpy(),width,label="TextBlob polarity")
    ax.bar(x+width/2,vader.spearman_r.to_numpy(),width,label="VADER compound")
    ax.axhline(0,color="black",linewidth=.6);ax.set_xticks(x,["Critic","Audience","Signed gap","Absolute gap"])
    ax.set(ylabel="Unadjusted Spearman correlation",title="Plot language and reception (validation films only)")
    ax.legend();fig.tight_layout();fig.savefig(folder/"07_marginal_sentiment_associations.png",dpi=200);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,4.8))
    gg=scored.groupby("split",sort=False)["has_text"].agg(["sum","count"]).reindex(["train","validation","test"])
    ax.bar(gg.index,gg["sum"].to_numpy());ax.set(ylabel="Available descriptions",title="TMDb / OMDb plot-text coverage by original cohort")
    offset=max(0.6, float(gg["sum"].max())*0.012)
    for i,v in enumerate(gg["sum"]):ax.text(i,v+offset,f"{v:,}",ha="center")
    ax.set_ylim(0,float(gg["sum"].max())*1.10+offset)
    fig.tight_layout();fig.savefig(folder/"05_frozen_split_plot_coverage.png",dpi=200);plt.close(fig)


def run(root: Path, config: dict, output: Path, analyzers: tuple | None = None) -> dict:
    require(not output.exists() or not any(output.iterdir()), f"Output directory not empty; choose a new output path: {output}")
    corpus, targets = load_inputs(root, config)
    frozen, v04 = check_v04_outputs(root, config)
    # Build film-level join without plot text in the comparator frame.
    frame_for_audit = corpus[["film_id", "split"]].merge(
        targets[["film_id", "split", *TARGETS]], on=["film_id", "split"],validate="one_to_one")
    validate_frozen_predictions(frame_for_audit, frozen, frozen["validation_metrics.csv"], config["expected"])
    tb_class,vader = analyzers if analyzers is not None else scorer_instances()
    scored = score_plots(corpus,tb_class,vader)
    comparisons, validation_preds, extra = incremental_analysis(scored, targets, frozen, config)
    standalone = standalone_validation_analysis(scored,targets,config)
    correlations = marginal_associations(scored,targets)
    require(len(validation_preds) == config["expected"]["validation"], "Validation predictions unexpectedly incomplete")
    require(not set(validation_preds.film_id).intersection(set(scored.loc[scored.split.eq("test"),"film_id"])), "Test IDs appeared in predictions")
    groupings=[]
    for column in ["split","description_source"]:
        for group, part in scored.loc[scored.has_text].groupby(column,dropna=False):
            groupings.append({"dimension":column,"group":str(group),"n":len(part),
                "textblob_mean_polarity":float(part.tb_polarity.mean()),
                "vader_mean_compound":float(part.vd_compound.mean()),
                "textblob_mean_subjectivity":float(part.tb_subjectivity.mean()),
                "class_agreement_rate":float(part.lexical_label_agreement.mean())})
    output.mkdir(parents=True,exist_ok=True)
    scored.to_csv(output/"plot_film_sentiment.csv.gz",index=False,compression={"method":"gzip","mtime":0},float_format="%.8g")
    comparisons.to_csv(output/"incremental_validation_comparisons.csv",index=False,float_format="%.12g")
    standalone.to_csv(output/"standalone_sentiment_validation.csv",index=False,float_format="%.12g")
    correlations.to_csv(output/"marginal_sentiment_associations.csv",index=False,float_format="%.12g")
    validation_preds.to_csv(output/"validation_predictions_numeric_only.csv",index=False,float_format="%.12g")
    pd.DataFrame(groupings).to_csv(output/"sentiment_by_source_and_split.csv",index=False,float_format="%.12g")
    label_rows=[]
    for method,labelcol in [("textblob","tb_label"),("vader","vd_label")]:
        for lab in ("negative","neutral","positive"):
            label_rows.append({"method":method,"label":lab,"n":int((scored[labelcol]==lab).sum()),
               "pct_of_scored":float(100*(scored[labelcol]==lab).sum()/max(1,scored.has_text.sum()))})
    pd.DataFrame(label_rows).to_csv(output/"sentiment_label_distribution.csv",index=False,float_format="%.12g")
    plot_figures(scored,comparisons,standalone,correlations,output)
    text=summarize(scored,comparisons,config,extra)
    text += "\nSTANDALONE SENTIMENT-ONLY VALIDATION (fixed-alpha Ridge; NOT TF-IDF)\n"
    text += standalone[["target","model","sentiment_only_mae","sentiment_only_r2"]].to_string(index=False,float_format=lambda v:f"{v:.5f}")+"\n"
    text += "\nUNADJUSTED MARGINAL ASSOCIATIONS (film-level; no test outcomes)\n"
    text += correlations[["split","target","lexical_feature","n_films","spearman_r"]].to_string(index=False,float_format=lambda v:f"{v:.4f}")+"\n"
    (output/"chapter26_summary.txt").write_text(text,encoding="utf-8")
    import importlib.metadata as meta
    versions={}
    for pkg in ("textblob","vaderSentiment","pandas","numpy","scikit-learn"):
        try:versions[pkg]=meta.version(pkg)
        except meta.PackageNotFoundError:versions[pkg]="not installed in synthetic test fixture"
    report={"status":"PASS_EXPLORATORY_RETROSPECTIVE_PLOT_SENTIMENT","phase":config["phase"],
        "canonical_films":len(scored),"scored_films":int(scored.has_text.sum()),
        "train":config["expected"]["train"],"validation":config["expected"]["validation"],
        "test_text_descriptively_scored":int(scored.loc[scored.split.eq("test"),"has_text"].sum()),
        "test_target_inference_performed":False,
        "selected_sources":scored.description_source.value_counts().to_dict(),
        "mean_label_agreement":float(scored.loc[scored.has_text,"lexical_label_agreement"].mean()),
        "reference_v04_status":v04["status"],"reference_v04_hash":digest(root/config["v04_dir"]/"report.json"),
        "input_sha256":{"corpus":digest(root/config["corpus_path"]),"targets":digest(root/config["targets_path"])},
        "fixed_residual_correction":config["residual_correction"],
        "tool_versions":versions,
        "limitations":["No verified historical pre-release text provenance","Lexical sentiment is not validated plot mood or opinion quality",
            "TF-IDF v0.4 validation was previously examined","No final-test labels evaluated","Descriptive test-text scoring occurs only in separately versioned study",
            "All 16 model/target combinations are displayed without validation selection"],
        "output_sha256":{}}
    for p in sorted(output.rglob("*")):
        if p.is_file() and p.name!="run_audit.json":
            report["output_sha256"][str(p.relative_to(output)).replace("\\","/")]=digest(p)
    (output/"run_audit.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(text)
    print("Saved:",output/"chapter26_summary.txt")
    return report


def main():
    parser=argparse.ArgumentParser(description="Run frozen Chapter 2.6 TMDb/OMDb plot sentiment and TF-IDF incremental experiment")
    parser.add_argument("--root",type=Path,required=True,help="Thesis repository root")
    parser.add_argument("--output",type=Path,default=None,help="New output directory; no overwrites")
    args=parser.parse_args()
    script_dir=Path(__file__).resolve().parent.parent
    config=json.loads((script_dir/"config/plot_sentiment_v01.json").read_text("utf-8"))
    root=args.root.resolve()
    output=args.output.resolve() if args.output else root/config["output_dir"]
    try:
        run(root,config,output)
    except Exception as e:
        print(f"HOLD_CHAPTER26_PLOT_SENTIMENT: {type(e).__name__}: {e}",file=sys.stderr)
        sys.exit(2)

if __name__=="__main__": main()
