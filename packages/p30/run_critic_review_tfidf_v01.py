#!/usr/bin/env python3
"""Train-only TF-IDF -> Ridge baseline on one-film critic review text.

Fits TF-IDF only on frozen train (1970-2014). Evaluates frozen validation
(2015-18). Does not vectorize/test 2019-2023. Descriptive post-release study.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TARGETS = ["critic_score","audience_score","signed_gap_audience_minus_critic","absolute_gap"]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",required=True)
    ap.add_argument("--input",default="reports/critic_review_tfidf_v01/critic_review_film_corpus.parquet")
    ap.add_argument("--output",default="reports/critic_review_tfidf_v01")
    ap.add_argument("--alpha",type=float,default=10.0)
    ap.add_argument("--max-features",type=int,default=50000)
    args=ap.parse_args()
    root=Path(args.root).expanduser().resolve()
    df=pd.read_parquet(root/args.input)
    if len(df)!=13180 or df.film_id.duplicated().any():
        raise ValueError("Expected 13,180 unique films")
    counts=df.split.value_counts().to_dict()
    if counts != {"train":9002,"validation":2297,"test":1881}:
        raise ValueError(f"Unexpected frozen temporal split: {counts}")
    if df[TARGETS].isna().any().any():
        raise ValueError("Missing scores")
    train=df[df.split=="train"]
    val=df[df.split=="validation"]
    # Do not transform or score final test; retain it as an unexamined cohort in this branch.
    vec=TfidfVectorizer(ngram_range=(1,2),max_features=args.max_features,min_df=5,
                        max_df=.95,stop_words="english",sublinear_tf=True,strip_accents="unicode",
                        dtype=np.float32)
    tr=vec.fit_transform(train.critic_text.fillna("").astype(str))
    va=vec.transform(val.critic_text.fillna("").astype(str))
    results=[]
    for t in TARGETS:
        y_train=train[t].to_numpy(dtype=float)
        y_val=val[t].to_numpy(dtype=float)
        ridge=Ridge(alpha=args.alpha,solver="lsqr")
        ridge.fit(tr,y_train)
        dummy=DummyRegressor(strategy="median")
        dummy.fit(np.zeros((len(y_train),1)),y_train)
        for name,pred in [("tfidf_ridge",ridge.predict(va)),("train_median_dummy",dummy.predict(np.zeros((len(y_val),1))) )]:
            results.append({"target":t,"method":name,"train_films":len(train),"validation_films":len(val),
                            "mae":float(mean_absolute_error(y_val,pred)),
                            "rmse":float(np.sqrt(mean_squared_error(y_val,pred))),
                            "r2":float(r2_score(y_val,pred))})
    output=root/args.output
    output.mkdir(parents=True,exist_ok=True)
    out=pd.DataFrame.from_records(results)
    out.to_csv(output/"validation_metrics.csv",index=False)
    header=["DMC — CRITIC-REVIEW TF-IDF v0.1", "Retrospective/post-outcome explanatory analysis; NOT prerelease forecasting",
            "Frozen splits: train 9,002; validation 2,297; test 1,881 (NOT scored)",
            f"Features: word 1-2-gram TF-IDF, maximum {args.max_features:,}; Ridge alpha {args.alpha}",
            f"Actual vocabulary features: {tr.shape[1]:,}",
            "", "VALIDATION METRICS (score points):",out.to_string(index=False,float_format=lambda x:f"{x:.4f}"),
            "", "IMPORTANT: critic-score target partially arises from critic reviews being modeled.",
            "No review-level random split; observations are films.",
            "Comparison to earlier plot-text TF-IDF is not apples-to-apples unless text provenance and splits are aligned."]
    (output/"tfidf_results.txt").write_text("\n".join(header)+"\n",encoding="utf-8")
    (output/"tfidf_run_spec.json").write_text(json.dumps({"alpha":args.alpha,"max_features":args.max_features,
          "vocabulary_size":tr.shape[1],"fit_only":"train","scored":"validation",
          "excluded":"test","stop_words":"english","ngram_range":[1,2]},indent=2)+"\n",encoding="utf-8")
    print("\n".join(header))
    print("\nFiles:",output/"tfidf_results.txt",output/"validation_metrics.csv")

if __name__=="__main__":main()
