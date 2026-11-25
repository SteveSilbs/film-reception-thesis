"""Produce cautious, side-by-side none-vs-English comparison tables and figures."""
from __future__ import annotations
import csv
import html
import json
import math
from pathlib import Path
import re
from collections import defaultdict

CSV_SOURCES={
    'word_svd':'validation_metrics.csv',
    'word_selection':'validation_metrics.csv',
    'matched_plot_review':'matched_validation_metrics.csv',
    'review_ridge':'review_tfidf_validation_metrics.csv',
    'divisive':None,
    'review_ablation':'validation_metrics.csv',
    'chronological_stack':'metrics.csv',
    'full_data_stack':'metrics.csv',
}
# Never match dissimilar cohorts or different models merely because they
# appear on the same line of different CSVs.
KEYS=['target','target_variable','model','model_name','method','scenario','population',
      'group','subset','condition','category','period','split','cohort','source',
      'review_support','support','review_bin','review_count_bin','fold','scope',
      'n','n_films','n_validation','sample_size','n_predictions','n_eval',
      'dataset','metric','estimator','baseline','variant','label','feature_family']
METRICS=['mae','rmse','r2','cv_mean_mae','cv_mean_rmse','cv_mean_r2',
         'mean_mae','mean_rmse','mean_r2','mse','median_absolute_error']
FAMILY_TOKENS=['review','tfidf','plot','ridge','svd','kbest','stack','signed','absolute']

def readcsv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def writecsv(path,rows,cols=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    if cols is None:cols=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)

def as_num(x):
    try:
        v=float(x)
        return v if math.isfinite(v) else None
    except (ValueError,TypeError):return None

def keystr(k):
    return '; '.join(f'{a}={v}' for a,v in k)

def normalize_rows(rows,experiment):
    out=[]
    for r in rows:
        d={k.strip().lower():v for k,v in r.items() if k is not None}
        attrs={k:d.get(k,'') for k in KEYS if d.get(k,'') not in ('',None)}
        metrics={m:as_num(d.get(m)) for m in METRICS if as_num(d.get(m)) is not None}
        # Some metrics CSVs contain 'median' baseline or per-quantile values only.
        if not metrics:continue
        if not attrs:attrs={'row_index':str(len(out))}
        out.append((attrs,metrics))
    return out

def extract_divisive(p:Path):
    j=json.loads(p.read_text(encoding='utf-8'))
    rows=[]
    for target,models in j.get('cv_performance',{}).items():
        for model,vals in models.items():
            rows.append({'target':target,'model':model,'n':str(j.get('eligible_films','')),
                'mae':vals.get('mae'),'rmse':vals.get('rmse'),'r2':vals.get('r2')})
    return rows

def read_metrics(out:Path,experiment):
    filename=CSV_SOURCES[experiment]
    if filename is None:
        p=out/'analysis_summary.json'
        if not p.exists():return [],f'Missing: {p}'
        return normalize_rows(extract_divisive(p),experiment),''
    p=out/filename
    if not p.is_file():return [],f'Missing: {p}'
    return normalize_rows(readcsv(p),experiment),''

def record_ids(records):
    result=defaultdict(list)
    for attrs,metrics in records:
        key=tuple(sorted(attrs.items()))
        result[key].append(metrics)
    return result

def compare_pair(exp, none, english):
    raw0,err0=read_metrics(none,exp)
    raw1,err1=read_metrics(english,exp)
    if err0 or err1:
        return [],[{'experiment':exp,'reason':err0 or err1}],''
    a=record_ids(raw0);b=record_ids(raw1)
    rows=[];unmatched=[]
    for key in sorted(set(a)|set(b)):
        left=a.get(key,[]);right=b.get(key,[])
        if not left or not right:
            unmatched.append({'experiment':exp,'reason':'UNMATCHED MODEL/COHORT','key':keystr(key),
                'none_rows':len(left),'english_rows':len(right)})
            continue
        if len(left)!=len(right):
            unmatched.append({'experiment':exp,'reason':'DUPLICATE KEY COUNT DIFFERENCE','key':keystr(key),
                'none_rows':len(left),'english_rows':len(right)})
            continue
        for i,(v0,v1) in enumerate(zip(left,right)):
            for metric in sorted(set(v0)&set(v1)):
                before=v0[metric];after=v1[metric]
                delta=after-before
                better=(delta<0) if metric!='r2' and not metric.endswith('_r2') else (delta>0)
                # MAE and RMSE lower are better; R2 higher is better.
                mae_like='mae' in metric or metric in ('rmse','mse') or 'rmse' in metric
                improvement=(before-after) if mae_like else (after-before)
                gain=(100*improvement/abs(before)) if before!=0 else None
                rows.append({'experiment':exp,'comparison_key':keystr(key),
                    'metric':metric,'none':round(before,8),'english':round(after,8),
                    'delta_english_minus_none':round(delta,8),
                    'improvement':round(improvement,8),
                    'improvement_percent':round(gain,5) if gain is not None else '',
                    'better':'english' if improvement>1e-10 else ('none' if improvement < -1e-10 else 'tied'),
                    'quick_unreportable':str('QUICK' in none.parts).lower()})
    return rows,unmatched,''

def top_term_overlap(none,english):
    a=none/'global_top10_absolute_gap.csv';b=english/'global_top10_absolute_gap.csv'
    if not a.is_file() or not b.is_file():return None
    aa=readcsv(a);bb=readcsv(b)
    if not aa or not bb:return None
    col=next((x for x in ['term','feature','ngram','text_feature'] if x in aa[0] and x in bb[0]),None)
    if not col:return None
    terms_a={r[col].strip().lower() for r in aa}
    terms_b={r[col].strip().lower() for r in bb}
    return {'terms_none':len(terms_a),'terms_english':len(terms_b),
        'overlap_count':len(terms_a&terms_b),
        'jaccard':round(len(terms_a&terms_b)/len(terms_a|terms_b),4) if terms_a|terms_b else None,
        'removed':', '.join(sorted(terms_a-terms_b)),'added':', '.join(sorted(terms_b-terms_a))}

def chart_pair(out:Path,rows):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return 'Matplotlib unavailable; skipped comparison plot'
    # Prefer target MAE; optional model rows for stacking are filtered to avoid
    # charting hundreds of subgroup comparisons in one figure.
    sub=[r for r in rows if r['metric']=='mae']
    if not sub:
        sub=[r for r in rows if r['metric']=='cv_mean_mae']
    if not sub:return 'No MAE values available for chart'
    if len(sub)>24:
        s=[r for r in sub if 'overall' in r['comparison_key'].lower() or 'pooled' in r['comparison_key'].lower()]
        sub=s[:24] if s else sub[:24]
    labels=[r['comparison_key'].replace('; ', '\n') for r in sub]
    # Keep chart readable: limit each label to 82 characters.
    labels=[x[:82]+'...' if len(x)>82 else x for x in labels]
    fig,ax=plt.subplots(figsize=(max(12,len(sub)*.75),max(5,len(sub)*.3)))
    import numpy as np
    x=np.arange(len(sub))
    w=.4
    ax.bar(x-w/2,[r['none'] for r in sub],width=w,label='None (original)',alpha=.83)
    ax.bar(x+w/2,[r['english'] for r in sub],width=w,label='English stopwords',alpha=.83)
    ax.set_ylabel('Mean absolute error (lower is better)')
    ax.set_title('Paired TF-IDF stopword comparison — '+out.name)
    ax.set_xticks(x);ax.set_xticklabels(labels,rotation=35,ha='right',fontsize=8)
    ax.grid(axis='y',alpha=.2);ax.legend(loc='best')
    fig.tight_layout()
    fig.savefig(out/'MAE_COMPARISON.png',dpi=160,bbox_inches='tight')
    plt.close(fig)
    return ''

def audit_completion(result_root:Path,exp:str):
    arms=[result_root/'results'/exp/a for a in ('none','english')]
    return [bool((a/'_PAIR_RUN_COMPLETE.json').is_file()) for a in arms]

def compare_experiments(root:Path,selected:list[str]):
    all_rows=[];all_unmatched=[];reports=[];all_film=[]
    from paired_film_checks import paired_film_improvements
    for exp in selected:
        dirname=root/'results'/exp
        no=dirname/'none';en=dirname/'english'
        complete=audit_completion(root,exp)
        if not all(complete):
            reports.append({'experiment':exp,'status':'NOT BOTH FINISHED', 'n_comparable_metrics':0,
                            'details':'Re-run batch to finish both arms'})
            continue
        rows,unmatched,err=compare_pair(exp,no,en)
        all_rows.extend(rows);all_unmatched.extend(unmatched)
        writecsv(dirname/'PAIRED_METRIC_COMPARISON.csv',rows)
        if rows:chart_pair(dirname,rows)
        paired,warn=paired_film_improvements(exp,no,en)
        if paired:all_film.extend(paired);writecsv(dirname/'PAIRED_FILM_BOOTSTRAP.csv',paired)
        if warn:writecsv(dirname/'PAIRED_FILM_WARNINGS.csv',[{'warning':x} for x in warn])
        term=top_term_overlap(no,en) if exp=='divisive' else None
        if term:writecsv(dirname/'TOP10_TERM_CHANGES.csv',[term])
        reports.append({'experiment':exp,'status':'COMPARABLE' if rows else 'NO_MATCHED_METRICS',
                        'n_comparable_metrics':len(rows),'n_unmatched':len(unmatched),
                        'none_better':sum(r['better']=='none' for r in rows),
                        'english_better':sum(r['better']=='english' for r in rows),
                        'term_overlap':term or ''})
    writecsv(root/'ALL_METRIC_COMPARISONS.csv',all_rows,
             ['experiment','comparison_key','metric','none','english','delta_english_minus_none',
              'improvement','improvement_percent','better','quick_unreportable'])
    writecsv(root/'ALL_UNMATCHED_METRICS.csv',all_unmatched)
    writecsv(root/'ALL_PAIRED_FILM_BOOTSTRAPS.csv',all_film)
    writecsv(root/'COMPARISON_SUMMARY.csv',reports)
    tr=[]
    for row in all_rows:
        if row['metric']!='mae' and row['metric']!='cv_mean_mae':continue
        key=row['comparison_key'].lower()
        if any(z in key for z in ['mean_only','training_mean','dummy']):continue
        tr.append(row)
    # More concise subset first; all measured metrics remain in CSV.
    short=tr[:65]
    fmt=lambda n:html.escape(str(n))
    htmlrows='\n'.join('<tr>'+''.join('<td>'+fmt(x)+'</td>' for x in
        (r['experiment'],r['comparison_key'],r['metric'],r['none'],r['english'],r['improvement_percent'],r['better']))+'</tr>' for r in short)
    badges='\n'.join('<li>'+fmt(r['experiment'])+': '+fmt(r['status'])+' ('+str(r['n_comparable_metrics'])+' numeric comparisons)</li>' for r in reports)
    doc=f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>DMC TF-IDF stopword ablation</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:1350px;margin:40px auto;padding:0 20px;color:#1a2530}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{border-bottom:1px solid #ddd;padding:7px;text-align:left}}th{{background:#e8f1f7;position:sticky;top:0}}tr:nth-child(even){{background:#f8f9fa}}.note{{border-left:3px solid #888;padding:10px 15px;background:#f7f7f7}}</style></head>
<body><h1>Chapter 2: English-stopword ablation</h1>
<p><b>Same code + data + folds for both arms, except TfidfVectorizer stop_words=None versus "english".</b></p>
<p class="note"><b>{'QUICK SMOKE TEST — NOT REPORTABLE' if 'QUICK' in root.parts else 'FULL EVALUATION'}</b><br>
Positive improvement % means English-stopword error is lower. Always verify the comparison key and film cohort. 
These are exploratory retrospective fits; critic-review wording is post-release. Results do not establish causality.</p>
<h2>Experiment status</h2><ul>{badges}</ul><h2>Model MAE comparison (sample)</h2>
<table><thead><tr><th>Experiment</th><th>Model/cohort</th><th>Metric</th><th>None</th><th>English</th><th>Improvement %</th><th>Winner</th></tr></thead><tbody>{htmlrows}</tbody></table>
<p>For the complete list of metrics, see ALL_METRIC_COMPARISONS.csv. For paired film-level uncertainty see ALL_PAIRED_FILM_BOOTSTRAPS.csv. For cases where model selection or cohort changes prevented a valid match, see ALL_UNMATCHED_METRICS.csv.</p>
<h2>Reading the result</h2><p>Lower MAE/RMSE and higher R² are favorable. Per-target or per-model winners are observations, not significance tests. Different models and time frames are not interchangeable; comparisons should be read within the same model and sample.</p>
<p>Character TF-IDF was deliberately not modified; it does not use word stop_words. The pre-existing feature ablation's 'without_stopwords' condition becomes partly redundant in the English arm and must not be interpreted as an independent second stopword-removal test.</p>
</body></html>'''
    (root/'COMPARE_ALL_EXPERIMENTS.html').write_text(doc,encoding='utf-8')
    return reports

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',required=True,type=Path)
    ap.add_argument('--experiments',default='',help='comma-separated experiment IDs; default all known')
    args=ap.parse_args()
    ex=[x.strip() for x in args.experiments.split(',') if x.strip()] or list(CSV_SOURCES)
    for x in compare_experiments(args.root,ex):print(x)
