#!/usr/bin/env python3
"""DMC Chapter 3.9 — read-only Phase 3.8 closeout, provenance, figures.
No inferential fits, no new hypothesis tests, no recoding of outcomes.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

EXPECTED_MASTER_SHA256 = "d8365233e31d46ddb00c6f8585092f64aad2a6f05c5ae8068b20ddc642a3aef2"
PERIODS = ["full_corpus", "exclude_1970s", "exclude_2019_to_2023", "years_1980_to_2018"]
DISPLAY = {"full_corpus": "1970–2023 (full)", "exclude_1970s": "1980–2023", "exclude_2019_to_2023": "1970–2018", "years_1980_to_2018": "1980–2018"}
HYPOTHESES = {
    "D01": ("critic_score", "genre_documentary", "Documentary–critic conditional-quantile association", "score points"),
    "G01": ("absolute_gap", "release_year_per_decade", "Historical upper-tail disagreement association", "score points per decade"),
}

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def load_csv(path: Path) -> list[dict]:
    with path.open("r",encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def require(condition: bool, message: str):
    if not condition:
        raise ValueError("SOURCE QA FAILED: " + message)

def num(x, key):
    try:
        v=float(x[key])
        if not math.isfinite(v): raise ValueError()
        return v
    except (KeyError, ValueError, TypeError):
        raise ValueError(f"Nonfinite or absent numeric field {key}: {x!r}")

def validate(periods: list[dict], bootstrap: list[dict]) -> dict:
    require(len(periods)==8, f"Expected 8 period-hypothesis rows, got {len(periods)}")
    require(len(bootstrap)==2, f"Expected 2 bootstrap rows, got {len(bootstrap)}")
    by_period={}
    for r in periods:
        key=(r.get("hypothesis_id"),r.get("period"))
        require(key not in by_period,f"Duplicate period/hypothesis {key}")
        require(r.get("hypothesis_id") in HYPOTHESES, f"Unexpected hypothesis {key}")
        require(r.get("period") in PERIODS,f"Unexpected period {key}")
        expected=HYPOTHESES[key[0]]
        require(r.get("target")==expected[0] and r.get("feature")==expected[1],f"Wrong feature/target {key}")
        require(r.get("status")=="FIT", f"Non-fit period comparison {key}: {r.get('status')}")
        require(int(r["design_rank"])==int(r["design_terms"]) and int(r["design_terms"])==28,f"Wrong design rank {key}")
        require(int(r["n_films"])>=10000, f"Unreasonably small restricted sample {key}")
        diff=num(r,"q90_coef")-num(r,"q10_coef")
        require(abs(diff-num(r,"q90_minus_q10"))<=1e-5, f"Quantile difference mismatch {key}")
        by_period[key]=r
    require(set(by_period)==set((h,p) for h in HYPOTHESES for p in PERIODS), "Period-hypothesis grid is incomplete")
    stats={}
    for r in bootstrap:
        h=r.get("hypothesis_id")
        require(h in HYPOTHESES and h not in stats,f"Unexpected/duplicate bootstrap hypothesis {h}")
        require(r.get("target")==HYPOTHESES[h][0] and r.get("feature")==HYPOTHESES[h][1],f"Bootstrap target/feature mismatch {h}")
        require(int(r["bootstrap_successes"])==299 and int(r["total_B"])==299 and int(r["original_B"])==99,f"Wrong resampling counts for {h}")
        require(r.get("post_selection_exploratory","").strip().lower()=="true",f"Post-selection flag absent {h}")
        require(r.get("holm_below_0p05","").strip().lower()=="true",f"Holm indicator absent {h}")
        require(r.get("status")=="EXPLORATORY_POST_SELECTION",f"Unexpected inference status {h}")
        full=num(by_period[(h,"full_corpus")],"q90_minus_q10")
        require(abs(num(r,"observed_delta")-full)<1e-5,f"Bootstrap/period estimate disagree for {h}")
        require(num(r,"ci95_percentile_low")<full<num(r,"ci95_percentile_high"),f"95% CI missing point estimate {h}")
        lo=num(r,"ci97p5_bonferroni_low");hi=num(r,"ci97p5_bonferroni_high")
        require(lo<full<hi and (lo>0 or hi<0),f"Adjusted CI not away from zero {h}")
        require(0 < num(r,"p_holm_two_selected")<0.05,f"Holm p out of range {h}")
        require(abs(num(r,"p_holm_two_selected")-min(1,2*num(r,"p_centered_bootstrap")))<1e-5,f"Holm p mismatch for identical p values {h}")
        values=[]
        for p in PERIODS:
            q=num(by_period[(h,p)],"q90_minus_q10")
            require(q*full>0,f"Direction reversal in {h}, {p}")
            require(abs(num(by_period[(h,p)],"full_sample_delta")-full)<1e-5,f"Full reference mismatch {h}, {p}")
            require(abs(num(by_period[(h,p)],"change_vs_full")-(q-full))<1e-5,f"Delta mismatch {h}, {p}")
            require(int(by_period[(h,"full_corpus")]["n_films"])==13180,f"Wrong canonical film count for {h}")
            values.append({"period":p,"display":DISPLAY[p],"n":int(by_period[(h,p)]["n_films"]),"delta":q,"change":q-full,"ratio_to_full":abs(q/full)})
        stats[h]={"target":HYPOTHESES[h][0],"feature":HYPOTHESES[h][1],"description":HYPOTHESES[h][2],"units":HYPOTHESES[h][3],"full_delta":full,"ci95":[num(r,"ci95_percentile_low"),num(r,"ci95_percentile_high")],"ci97p5":[lo,hi],"p_holm":num(r,"p_holm_two_selected"),"bootstrap_se":num(r,"bootstrap_se"),"periods":values,"min_restricted_ratio":min(x["ratio_to_full"] for x in values[1:]),"all_same_sign":True}
    require(len(stats)==2,"Bootstrap coverage incomplete")
    return stats

def figure(stats:dict, h:str, dest:Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows=stats[h]["periods"]
    fig,ax=plt.subplots(figsize=(10,4.6))
    y=range(len(rows))
    values=[r["delta"] for r in rows]
    bars=ax.barh(list(y),values)
    ax.set_yticks(list(y),[r["display"] for r in rows]);ax.invert_yaxis()
    ax.axvline(0,color="black",linewidth=.8)
    ax.set_xlabel(f"Q90 − Q10 quantile-regression coefficient ({stats[h]['units']})")
    ax.set_title(f"{h}: {stats[h]['description']}\nPeriod restriction sensitivity (point estimates only)")
    margin=max(0.65,max(abs(v) for v in values)*0.13)
    ax.set_xlim(min(0,min(values))-margin,max(0,max(values))+margin)
    for b,v in zip(bars,values):
        xpos=v-.02*margin if v<0 else v+.07*margin
        ax.text(xpos,b.get_y()+b.get_height()/2,f"{v:+.2f}",va="center",ha="right" if v<0 else "left",fontsize=10)
    fig.text(.08,.02,"Restricted models have no separate bootstrap intervals; plots are not causal effects.",fontsize=9)
    fig.tight_layout(rect=[0,.055,1,1])
    fig.savefig(dest,dpi=200,bbox_inches="tight")
    plt.close(fig)

def narrative(stats:dict, hashes:dict) -> str:
    d=stats["D01"];g=stats["G01"]
    dr=d["periods"][-1];gr=g["periods"][-1]
    gd=g["periods"][2]
    pct_d=100*(1-dr["ratio_to_full"])
    pct_g=100*(1-gr["ratio_to_full"])
    pct_g_recent=100*(1-gd["ratio_to_full"])
    return f"""# Chapter 3.9 — Distributional Inference Closeout (read-only)

**Classification:** Post-selection exploratory; not independent confirmation, not causal.

**Corpus:** 13,180 unique films. Frozen source SHA-256: `{EXPECTED_MASTER_SHA256}`.

## Two previously selected contrasts

| ID | Outcome / term | Q90−Q10 estimate | 95% paired bootstrap CI | Holm p (two selected tests) |
|---|---|---:|---|---:|
| D01 | Critic Score / documentary | {d['full_delta']:+.3f} points | [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] | {d['p_holm']:.6f} |
| G01 | Absolute Gap / release year per decade | {g['full_delta']:+.3f} points/decade | [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}] | {g['p_holm']:.6f} |

The 299 film-level bootstrap draws include 99 retained from Chapter 3.7. Additional draws improve Monte Carlo resolution; they are not an independent data replication. Both Holm-adjusted p-values sit at the 299-draw resolution floor. P-values control the two *selected* tests, not the original hypothesis discovery process.

## Historical sensitivity

**D01.** The documentary coefficient differs considerably between the lower and upper conditional Critic Score quantiles: {d['full_delta']:+.2f} points. The same-signed contrast ranges from {min(x['delta'] for x in d['periods']):+.2f} to {max(x['delta'] for x in d['periods']):+.2f} across historical restrictions. Under 1980–2018, it changes to {dr['delta']:+.2f}, an attenuation in magnitude of {pct_d:.1f}%. The evidence is **relatively stable in both direction and magnitude**. Score ceilings and differential cohort selection remain possible contributors.

**G01.** For Absolute Gap, the full-sample release-year contrast is {g['full_delta']:+.2f} points per decade between conditional Q90 and Q10. Excluding 2019–2023 lowers the contrast to {gd['delta']:+.2f} ({pct_g_recent:.1f}% attenuation). Restricting to 1980–2018 yields {gr['delta']:+.2f} ({pct_g:.1f}% attenuation). All period point estimates are positive, but **the magnitude is sensitive to recent films**. The period restrictions have no separately computed uncertainty intervals; sign consistency does not show statistical significance in the subsets.

## Thesis-safe interpretation

> Exploratory conditional quantile regression identified two pronounced distributional associations in the retrospective Rotten Tomatoes cohort. Documentary status was much more strongly associated with improved lower-quantile Critic Scores than upper-quantile Critic Scores (Q90−Q10 coefficient difference −33.68 points). This difference remained similar in three historically restricted samples. A release-year association with Absolute Gap was substantially larger at the upper than lower conditional quantile (Q90−Q10 difference +3.23 points per decade); however, restricting the period to 1980–2018 reduced the difference to +1.57 points per decade. Paired film-level bootstrapping with 299 replicates produced 95% intervals excluding zero for both full-cohort contrasts, although the contrasts were chosen after inspecting the same data, and the nominal corrections cover only the two selected tests. The results identify distributional heterogeneity in the observed cohort, not a causal influence of genre, time, or changes in critic–audience disagreement.

## Important constraints

- A 0–100 bounded, integer-valued score scale can produce ceiling/floor effects and nonunique quantile solutions.
- The dataset is a retrospectively observed, selected Rotten Tomatoes snapshot, rather than a random draw of all theatrical releases.
- Films are treated as exchangeable within the paired-row bootstrap; this does not resolve score-update or historical-selection bias.
- The period-restricted fits show point estimates only. They cannot support claims of individually significant restricted-sample effects or equivalence across periods.
- Signed Gap and Absolute Gap derive algebraically from Critic Score and Audience Score.
- The Phase 5L writer early-career coefficient discrepancy remains unresolved: historical originals (+2.780545 Critic, +1.272139 Audience) versus Chapter 3.3 v0.2 (+2.335390, +0.920094). Do not label the writer analysis an exact replication.
- The three consistent actor-stage effects and the 12/12 evaluable spline fit improvements remain part of Chapter 3.6's broader exploratory synthesis, rather than evidence newly tested here.

## Recommendation

**Stop exploratory model proliferation for Chapter 3.** Preserve the present sensitivity results, complete the original-versus-new writer model specification audit, and move to final thesis text, figures, methods, and limitations. Any new confirmatory claim requires genuinely independent data or a prospectively locked evaluation design.

## Provenance

The analysis is a deterministic formatting and QA closeout. It fits **no models and conducts no new statistical tests**. File hashes are recorded in `chapter39_source_manifest.json`.
"""

def run(period_path:Path,bootstrap_path:Path,summary_path:Path|None,out:Path,master:Path|None=None) -> dict:
    for p in [period_path,bootstrap_path]:
        require(p.is_file(), f"Missing input: {p}")
    if summary_path is not None: require(summary_path.is_file(),f"Missing summary: {summary_path}")
    require(not out.exists() or not any(out.iterdir()), f"Output directory not empty; use a new path: {out}")
    if master is not None:
        require(master.is_file(),f"Missing master file: {master}")
        require(sha256(master)==EXPECTED_MASTER_SHA256,"Canonical master SHA-256 does not match frozen cohort")
    s=validate(load_csv(period_path),load_csv(bootstrap_path))
    out.mkdir(parents=True,exist_ok=True)
    source_paths=[period_path,bootstrap_path]+([summary_path] if summary_path else [])+([master] if master else [])
    h={str(p):{"sha256":sha256(p),"bytes":p.stat().st_size} for p in source_paths}
    (out/"chapter39_evidence_closeout.md").write_text(narrative(s,h),encoding="utf-8")
    (out/"chapter39_two_hypotheses.json").write_text(json.dumps(s,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    manifest={"status":"PASS_READ_ONLY_POST_SELECTION_CLOSEOUT","no_new_models":True,"no_new_tests":True,"frozen_master_sha256":EXPECTED_MASTER_SHA256,"master_verified_locally":master is not None,"inputs":h,"original_bootstrap_draws":99,"extended_bootstrap_draws":299,"open_writer_specification_audit":True}
    (out/"chapter39_source_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    for k in HYPOTHESES: figure(s,k,out/f"chapter39_figure_{k}_period_sensitivity.png")
    lines=["DMC Chapter 3.9 — READ-ONLY DISTRIBUTIONAL EVIDENCE CLOSEOUT","STATUS: PASS_READ_ONLY_POST_SELECTION_CLOSEOUT","Canonical films=13,180; no new model fits or significance tests","Bootstrap B=299 (99 original plus 200 extended). Both hypotheses post-selection exploratory."]
    for k in HYPOTHESES:
        x=s[k];last=x["periods"][-1]
        lines.append(f"{k}: Q90−Q10={x['full_delta']:+.5f}; CI95 [{x['ci95'][0]:+.5f},{x['ci95'][1]:+.5f}]; Holm p={x['p_holm']:.6f}; 1980–2018={last['delta']:+.5f}; retained magnitude={last['ratio_to_full']*100:.1f}%")
    lines.extend(["D01 relatively stable magnitude; G01 directionally stable but recent-year sensitive.","Historical writer v0.2/v0.5 specification discrepancy still open.","STOP further unplanned Chapter 3 inference; prepare final thesis reporting.","Output="+str(out)])
    (out/"chapter39_summary.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return {"status":manifest["status"],"output":str(out),"hypotheses":s}

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root",type=Path,help="DMC repository root; enables canonical SHA validation and default input paths")
    a.add_argument("--period",type=Path)
    a.add_argument("--bootstrap",type=Path)
    a.add_argument("--summary",type=Path)
    a.add_argument("--output",type=Path)
    v=a.parse_args()
    root=v.root
    pdir=root/"reports/chapter3/phase3_8_quantile_sensitivity_v01" if root else None
    pp=v.period or (pdir/"chapter38_period_restriction_sensitivity.csv" if pdir else None)
    bb=v.bootstrap or (pdir/"chapter38_extended_bootstrap_tests.csv" if pdir else None)
    ss=v.summary or (pdir/"chapter38_summary.txt" if pdir else None)
    out=v.output or (root/"reports/chapter3/phase3_9_final_evidence_closeout_v01" if root else None)
    a.error("Supply --root or explicit --period, --bootstrap, --output") if pp is None or bb is None or out is None else None
    master=root/"data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet" if root else None
    r=run(pp,bb,ss,out,master)
    print("STATUS:",r["status"])
    for k,x in r["hypotheses"].items(): print(k,"full",round(x["full_delta"],5),"1980–2018",round(x["periods"][-1]["delta"],5),"Holm p",x["p_holm"])
    print("Saved:",out/"chapter39_summary.txt")
if __name__=="__main__":main()
