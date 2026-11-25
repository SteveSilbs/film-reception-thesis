"""Phase 6S Critic Score extension; point-in-time film features are retrospective."""
import argparse
import hashlib
import tempfile
from datetime import datetime
from pathlib import Path
import json
import numpy as np
import pandas as pd

FRAME = 'data/processed/phase6s_v04_film_analysis_features.parquet'
HASH = '7e4f04a6766f0590336c92c2cd146dcc34aff5b1291c6caaecf6a765baa5514d'
GENRES = ['genre_'+k for k in ('action','comedy','drama','horror','documentary','animation','romance','mystery_thriller')]
METHODS = {'TextBlob':'mean_textblob_polarity','VADER':'mean_vader_compound'}
PERIODS = ('discovery_1970_2014','replication_2015_2023')

def cohort(root):
    path = root/FRAME
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASH:
        raise ValueError('Phase 6S v0.4 frame differs from the hash in the frozen v0.5 specification.')
    d = pd.read_parquet(path)
    ids=d.film_id.astype('string').str.strip()
    if len(d)!=13180 or ids.isna().any() or ids.eq('').any() or ids.duplicated().any():
        raise ValueError('Expected 13,180 unique film identifiers.')
    d['film_id']=ids
    y=d.release_year_us
    d['split']=np.select([y.between(1970,2014),y.between(2015,2018),y.between(2019,2023)],['train','validation','test'],default='unknown')
    counts=d.split.value_counts().to_dict()
    if not np.array_equal(d.period.to_numpy(),np.where(d.split=='train',PERIODS[0],PERIODS[1])):
        raise ValueError('Phase 6S period mismatch.')
    d=d.loc[d.review_count>=5].sort_values('film_id').reset_index(drop=True)
    if d.period.value_counts().to_dict()!=dict(zip(PERIODS,[8501,4146])):
        raise ValueError('Phase 6S principal cohort mismatch.')
    return d,counts

def design(d, method):
    cols={'intercept':np.ones(len(d)),'log_reviews':np.log1p(d.review_count)}
    for era in ('1990_2004','2005_2014','2015_2023'):
        cols[era]=(d.era==era).astype(float)
    cols.update({g:d[g] for g in GENRES})
    if method: cols['sentiment']=d[METHODS[method]]
    return pd.DataFrame(cols,index=d.index,dtype=float)

def fit(train,test,method,interval=False):
    x=design(train,method); z=design(test,method)
    sd=None
    if method:
        mean=x.sentiment.mean();sd=x.sentiment.std(ddof=1)
        if not np.isfinite(sd) or sd<=0:raise ValueError('Invalid training sentiment SD.')
        x['sentiment']=(x.sentiment-mean)/sd
        z['sentiment']=(z.sentiment-mean)/sd
    cols=[]
    for c in x:
        if np.linalg.matrix_rank(x[cols+[c]].to_numpy())>len(cols):cols.append(c)
    if method and 'sentiment' not in cols:raise ValueError('Sentiment is not identified.')
    X=x[cols].to_numpy(); y=train.critic_score.to_numpy(float)
    beta=np.linalg.lstsq(X,y,rcond=None)[0]
    pred=z[cols].to_numpy()@beta
    result={}
    if interval:
        pinv=np.linalg.pinv(X)
        h=np.einsum('ij,ji->i',X,pinv)
        if np.any(h>=1-1e-10):raise ValueError('HC3 unavailable due to leverage.')
        err=(y-X@beta)/(1-h)
        se=np.sqrt(np.sum((pinv[-1]*err)**2))
        result=dict(points_per_sd=beta[-1],ci95_low=beta[-1]-1.959964*se,ci95_high=beta[-1]+1.959964*se,sentiment_sd=sd)
    return pred,result

def metrics(y,pred):
    if not np.isfinite(pred).all():raise ValueError('Non-finite predictions.')
    e=y-pred
    return dict(mae=np.abs(e).mean(),rmse=np.sqrt(np.mean(e**2)),r2=1-np.sum(e**2)/np.sum((y-y.mean())**2))

def run(root,splits):
    d,counts=cohort(root)
    parent=root/'reports'/'phase6s'/'critic_sentiment_extension'
    parent.mkdir(parents=True,exist_ok=True)
    from uuid import uuid4
    out=parent/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8])
    out.mkdir()
    primary=[]
    for period in PERIODS:
        block=d.loc[d.period==period]
        for method in METHODS:
            _,effect=fit(block,block,method,interval=True)
            primary.append(dict(period=period,method=method,n=len(block),**effect))
    estimates=pd.DataFrame(primary)
    estimates.to_csv(out/'critic_points_per_sd.csv',index=False)
    print(estimates.to_string(index=False),flush=True)
    print('Results:',out,flush=True)
    audit=dict(frame_sha256=HASH, canonical_films=13180,
               period_source='stored frozen Phase 6S period', year_group_counts_before_filter=counts,
               year_group_counts_after_filter=d.split.value_counts().to_dict(),
               official_phase1c_assignments_verified=False, eligibility='five or more reviews',
               interval='individual HC3 normal 95% intervals')
    (out/'cohort_audit.json').write_text(json.dumps(audit,indent=2))
    if splits:
        official=pd.read_parquet(splits) if splits.suffix.lower()=='.parquet' else pd.read_csv(splits,dtype=str)
        full=pd.read_parquet(root/FRAME,columns=['film_id','release_year_us'])
        for t in (official,full): t['film_id']=t.film_id.astype('string').str.strip()
        if len(official)!=len(full) or set(official.film_id)!=set(full.film_id):
            raise ValueError('Official reference IDs differ. Period coefficients were saved.')
        aligned=official.set_index('film_id').loc[full.film_id]
        groups=pd.cut(full.release_year_us,[1969,2014,2018,2023],labels=['train','validation','test'])
        for c in aligned:
            if not any(k in c.lower() for k in ('split','partition','assignment','period','cohort','set')):continue
            pairs=pd.DataFrame({'label':aligned[c].to_numpy(),'year_group':groups.to_numpy()}).drop_duplicates()
            if len(pairs)==3 and pairs.label.nunique()==3 and pairs.year_group.nunique()==3:
                audit.update(official_phase1c_assignments_verified=True,assignment_column=c,assignment_mapping=pairs.to_dict('records'))
                break
        (out/'cohort_audit.json').write_text(json.dumps(audit,indent=2))
    print('Release-year group counts before review filter:',counts,flush=True)
    scores=[]; predicted=[]
    def record(block,scope,predictions):
        y=block.critic_score.to_numpy(float)
        base=metrics(y,predictions['baseline'])
        for name,pred in predictions.items():
            m=metrics(y,pred)
            scores.append(dict(evaluation=scope,model=name,n=len(y),**m,delta_r2=m['r2']-base['r2'],mae_reduction=base['mae']-m['mae']))
        predicted.append(pd.DataFrame(dict(film_id=block.film_id,evaluation=scope,critic_score=y,**predictions)))
    for period in PERIODS:
        b=d.loc[d.period==period].reset_index(drop=True)
        salt='DMC_PHASE6S_V05_FROZEN|'+period+'|'
        keys=[hashlib.sha256((salt+str(i)).encode()).hexdigest() for i in b.film_id]
        folds=np.empty(len(b),int); folds[np.argsort(keys)]=np.arange(len(b))%5
        preds={}
        for method in [None,*METHODS]:
            pred=np.empty(len(b))
            for k in range(5):
                pred[folds==k],_=fit(b.loc[folds!=k],b.loc[folds==k],method)
            preds[method or 'baseline']=pred
        record(b,'within_period_cv_'+period,preds)
    for split in ('validation','test'):
        b=d.loc[d.split==split]
        preds={m or 'baseline':fit(d.loc[d.split=='train'],b,m)[0] for m in [None,*METHODS]}
        record(b,'release_year_'+split,preds)
    pd.DataFrame(scores).to_csv(out/'predictive_metrics.csv',index=False)
    pd.concat(predicted).to_csv(out/'film_predictions.csv',index=False)
    print('Predictive checks complete:',out)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,default=Path.cwd())
    cli.add_argument('--splits',type=Path)
    args=cli.parse_args();root=args.root.resolve()
    run(root,root/args.splits if args.splits else None)
