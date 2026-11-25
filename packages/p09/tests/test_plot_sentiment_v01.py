"""Synthetic tests; no third-party plot corpus required."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location("plot_sentiment",ROOT/"scripts"/"run_plot_description_sentiment_v01.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class FakeBlob:
    def __init__(self, s):
        polarity=0.5 if "amazing" in s.lower() else -0.4 if "terrible" in s.lower() else 0.0
        self.sentiment=SimpleNamespace(polarity=polarity,subjectivity=0.8 if polarity else .2)

class FakeVader:
    def polarity_scores(self, s):
        score=.65 if "amazing" in s.lower() else -.5 if "terrible" in s.lower() else 0
        return {"compound":score,"pos":.6 if score>0 else .1,"neg":.6 if score<0 else .1,"neu":.3 if score else .8}


def generate_frame(n=30,train=15,val=10):
    texts=["An amazing adventure across the universe and beyond ordinary limits of humanity" if i%2 else
           "A terrible danger threatens the city and a family must escape the deadly mystery" for i in range(n)]
    rows=[];target=[]
    for i,text in enumerate(texts):
        split="train" if i<train else "validation" if i<train+val else "test"
        has=i not in (0,train)
        text=text if has else None
        s=50+(12 if i%2 else -9)+i%7
        a=54+(8 if i%2 else -6)+i%5
        rows.append({"film_id":f"f{i:04d}","split":split,"description_text":text,"has_text":has,
                     "description_source":"tmdb_overview" if has else None,
                     "description_sha256":hashlib.sha256(text.encode()).hexdigest() if has else None,
                     "description_words":len(text.split()) if has else 0})
        target.append({"film_id":f"f{i:04d}","split":split,"critic_score":s,"audience_score":a,
                       "signed_gap_audience_minus_critic":a-s,"absolute_gap":abs(a-s)})
    return pd.DataFrame(rows),pd.DataFrame(target)


def test_thresholds():
    assert m.label_textblob(.05)=="neutral"
    assert m.label_textblob(-.05)=="neutral"
    assert m.label_textblob(.051)=="positive"
    assert m.label_vader(.05)=="positive"
    assert m.label_vader(-.05)=="negative"


def test_normalization_preserves_punctuation():
    assert m.normalize("  NO! &amp; not good.\n") == "NO! & not good."


def test_text_scoring_no_targets():
    f,_=generate_frame()
    g=m.score_plots(f,FakeBlob,FakeVader())
    assert len(g)==len(f)
    assert g.loc[0,"tb_label"]=="unscored"
    assert pd.isna(g.loc[0,"tb_polarity"])
    assert not any(col in g.columns for col in m.TARGETS)
    assert not any(col in g.columns for col in ["description_text","imdb_id","title"])


def test_corpus_invariant_and_hash_check():
    f,_=generate_frame()
    e={"canonical_films":30,"with_text":28,"tmdb":28,"omdb":0,"train":15,"validation":10,"test":5}
    m.check_text_corpus(f,e)
    f.loc[1,"description_text"]="Changed text"
    with pytest.raises(ValueError,match="hash changed"):
        m.check_text_corpus(f,e)


def test_duplicates_disallowed():
    f,_=generate_frame()
    f.loc[0,"film_id"]=f.loc[1,"film_id"]
    e={"canonical_films":30,"with_text":28,"tmdb":28,"omdb":0,"train":15,"validation":10,"test":5}
    with pytest.raises(ValueError,match="Missing/duplicate"):
        m.check_text_corpus(f,e)


def test_design_missing_indicated():
    f,_=generate_frame()
    sc=m.score_plots(f,FakeBlob,FakeVader())
    x=m.design_features(sc,["tb_polarity","vd_compound","log_plot_words"])
    assert x.shape==(30,4)
    assert x[0,-1]==1 and x[1,-1]==0
    assert np.isfinite(x).all()


def test_bootstrap_pairing():
    y=np.array([1.,3.,5.,7.,9.])
    base=y+2
    cand=y+1
    a=m.bootstrap_delta_mae(y,base,cand,199,3)
    b=m.bootstrap_delta_mae(y,base,cand,199,3)
    assert a==b and a[0]==1 and a[1]==1 and a[2]==1


def test_unscored_test_is_never_outcome_inference():
    f,t=generate_frame()
    sc=m.score_plots(f,FakeBlob,FakeVader())
    train=f[f.split=='train'];val=f[f.split=='validation']
    ao={"film_id":train.film_id.tolist()};vp={"film_id":val.film_id.tolist()}
    for target in m.TARGETS:
        ao[f"pred_{target}"]=np.full(len(train),25.).tolist()
        vp[f"pred_selected_{target}"]=np.full(len(val),25.).tolist()
    frozen={"selected_train_oof_predictions.csv":pd.DataFrame(ao),"validation_predictions.csv":pd.DataFrame(vp)}
    cfg={"expected":{"train":15,"validation":10},"residual_correction":{"alpha":100.0,"seed":2026,"bootstrap_reps":19,"models":{"both_tools":["tb_polarity","vd_compound"]}}}
    table,pred,_=m.incremental_analysis(sc,t,frozen,cfg)
    assert len(table)==4 and len(pred)==len(val)
    assert set(pred.film_id).isdisjoint(set(f[f.split=='test'].film_id))


def setup_fixture(tmp_path, monkeypatch):
    f,t=generate_frame()
    root=tmp_path/"repo";root.mkdir()
    (root/"corpus.parquet").write_text(f.to_csv(index=False))
    (root/"targets.parquet").write_text(t.to_csv(index=False))
    # Simulate parquet reading using CSV in this lightweight test environment.
    monkeypatch.setattr(m.pd,"read_parquet",lambda path: pd.read_csv(path,dtype={"film_id":str}))
    directory=root/"v04";directory.mkdir()
    ao={"film_id":f.loc[f.split=='train',"film_id"].tolist()};vp={"film_id":f.loc[f.split=='validation',"film_id"].tolist()}
    selected=[];metrics=[]
    tvals=t[t.split=='validation']
    for targ in m.TARGETS:
        p=np.full(len(tvals),float(tvals[targ].median()),dtype=float)
        ao[f"pred_{targ}"]=np.full((f.split=='train').sum(),float(t[t.split=='train'][targ].median()))
        vp[f"pred_selected_{targ}"]=p
        selected.append({"target":targ,"representation":"char_wb_3to5","alpha":10})
        metrics.append({"model":"selected_ridge","target":targ,"mae":mean_absolute_error(tvals[targ],p),"r2":r2_score(tvals[targ],p)})
    a={"selected_train_oof_predictions.csv":pd.DataFrame(ao),"validation_predictions.csv":pd.DataFrame(vp),
       "selected_configs.csv":pd.DataFrame(selected),"validation_metrics.csv":pd.DataFrame(metrics)}
    hashes={}
    for name,df in a.items():
        df.to_csv(directory/name,index=False)
        hashes[name]=m.digest(directory/name)
    cfg={"phase":"chapter2_6_plot_description_sentiment","corpus_path":"corpus.parquet","targets_path":"targets.parquet",
        "corpus_sha256":m.digest(root/"corpus.parquet"),"targets_sha256":m.digest(root/"targets.parquet"),
        "v04_dir":"v04","v04_status":"PASS_V04_TFIDF_TRAIN_CV_VALIDATION_ONLY",
        "expected":{"canonical_films":30,"with_text":28,"tmdb":28,"omdb":0,"train":15,"validation":10,"test":5},
        "residual_correction":{"alpha":100.0,"models":{"textblob_only":["tb_polarity","tb_subjectivity"],"vader_only":["vd_compound"],
         "both_tools":["tb_polarity","tb_subjectivity","vd_compound"],"both_plus_length_sensitivity":["tb_polarity","tb_subjectivity","vd_compound","log_plot_words"]},"bootstrap_reps":19,"seed":2026}}
    report={"status":"PASS_V04_TFIDF_TRAIN_CV_VALIDATION_ONLY","test_transform_or_prediction_performed":False,
        "input_hashes":{"corpus":cfg["corpus_sha256"],"targets":cfg["targets_sha256"]},"output_sha256":hashes}
    (directory/"report.json").write_text(json.dumps(report))
    return root,cfg


def test_end_to_end_frozen_fixture(tmp_path, monkeypatch):
    root,cfg=setup_fixture(tmp_path,monkeypatch)
    out=root/"new_phase"
    result=m.run(root,cfg,out,(FakeBlob,FakeVader()))
    assert result["status"].startswith("PASS_")
    assert result["scored_films"]==28
    assert (out/"incremental_validation_comparisons.csv").is_file()
    assert (out/"figures/04_validation_r2_tfidf_vs_sentiment.png").is_file()
    assert result["test_target_inference_performed"] is False
    pred=pd.read_csv(out/"validation_predictions_numeric_only.csv")
    assert len(pred)==10 and not set(pred.film_id).intersection(set(f"f{i:04d}" for i in range(25,30)))
    with pytest.raises(ValueError,match="not empty"):
        m.run(root,cfg,out,(FakeBlob,FakeVader()))


def test_source_hash_guard(tmp_path,monkeypatch):
    root,cfg=setup_fixture(tmp_path,monkeypatch)
    (root/"corpus.parquet").write_text("Corrupted content")
    with pytest.raises(ValueError,match="hash changed"):
        m.run(root,cfg,root/"new_phase",(FakeBlob,FakeVader()))


def test_frozen_prediction_integrity_guard(tmp_path,monkeypatch):
    root,cfg=setup_fixture(tmp_path,monkeypatch)
    (root/"v04"/"validation_predictions.csv").write_text("film_id,wrong\nf900,1\n")
    with pytest.raises(ValueError,match="output changed"):
        m.run(root,cfg,root/"new_phase",(FakeBlob,FakeVader()))


def test_test_outcomes_quarantined_before_modeling(tmp_path,monkeypatch):
    root,cfg=setup_fixture(tmp_path,monkeypatch)
    corpus,targets=m.load_inputs(root,cfg)
    assert len(corpus)==30 and len(targets)==30
    assert targets.loc[targets.split.eq("test"),m.TARGETS].isna().all().all()
    assert targets.loc[targets.split.eq("train"),m.TARGETS].notna().all().all()
