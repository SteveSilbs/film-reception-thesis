from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

PHASE5H_V01_VERSION = "tier3_runtime_reception_time_signal_hunt_v0.1"
EXPECTED_FILM_ROWS = 13_180
SNAPSHOT_YEAR = 2023
RUNTIME_BANDS = [
    ("<80", -np.inf, 80),
    ("80–89", 80, 90),
    ("90–99", 90, 100),
    ("100–109", 100, 110),
    ("110–119", 110, 120),
    ("120–134", 120, 135),
    ("135–149", 135, 150),
    ("150–179", 150, 180),
    ("180+", 180, np.inf),
]
META_REQUIRED = {"film_id","release_year","release_decade","genre_primary_rt","runtime_minutes_primary","runtime_primary_source"}
OUTCOME_REQUIRED = {"film_id","critic_score","audience_score","score_gap"}

@dataclass(frozen=True)
class RuntimeAudit:
    film_rows: int
    runtime_complete_rows: int
    runtime_missing_rows: int
    runtime_coverage: float
    min_year: int
    max_year: int


def build_phase5h_film_frame_v01(metadata: pd.DataFrame, outcomes: pd.DataFrame, *, expected_rows: int = EXPECTED_FILM_ROWS):
    mm = META_REQUIRED - set(metadata.columns); mo = OUTCOME_REQUIRED - set(outcomes.columns)
    if mm: raise ValueError(f"Phase 5H metadata missing columns: {sorted(mm)}")
    if mo: raise ValueError(f"Phase 5H outcomes missing columns: {sorted(mo)}")
    for label, df in (("metadata", metadata),("outcomes", outcomes)):
        if df["film_id"].isna().any() or df["film_id"].astype(str).duplicated().any():
            raise ValueError(f"Phase 5H {label} requires unique non-null film_id values")
    if len(metadata)!=expected_rows or len(outcomes)!=expected_rows:
        raise ValueError(f"Phase 5H requires exactly {expected_rows:,} frozen film rows")
    m = metadata[list(META_REQUIRED)].copy(); o = outcomes[list(OUTCOME_REQUIRED)].copy()
    m["film_id"]=m["film_id"].astype(str); o["film_id"]=o["film_id"].astype(str)
    if set(m.film_id)!=set(o.film_id): raise ValueError("Phase 5H metadata/outcomes film universes differ")
    f=m.merge(o,on="film_id",validate="one_to_one")
    for c in ["release_year","release_decade","runtime_minutes_primary","critic_score","audience_score","score_gap"]:
        f[c]=pd.to_numeric(f[c],errors="coerce")
    if f[["release_year","release_decade","critic_score","audience_score","score_gap"]].isna().any().any():
        raise ValueError("Phase 5H requires complete year and reception outcomes")
    if not np.allclose(f.audience_score-f.critic_score,f.score_gap,atol=1e-9): raise ValueError("Phase 5H score_gap is inconsistent")
    if not ((f.release_year//10)*10 == f.release_decade).all(): raise ValueError("Phase 5H release_decade is inconsistent")
    f["release_year"]=f.release_year.astype(int); f["release_decade"]=f.release_decade.astype(int)
    f["genre_primary_rt"]=f.genre_primary_rt.fillna("<missing>").astype(str)
    f["runtime_primary_source"]=f.runtime_primary_source.fillna("<missing>").astype(str)
    f.loc[~(f.runtime_minutes_primary>0),"runtime_minutes_primary"]=np.nan
    f["runtime_available"]=f.runtime_minutes_primary.notna()
    f["is_partial_snapshot_year"]=f.release_year.eq(SNAPSHOT_YEAR)
    n=int(f.runtime_available.sum())
    audit=RuntimeAudit(len(f),n,len(f)-n,float(n/len(f)),int(f.release_year.min()),int(f.release_year.max()))
    return f.sort_values(["release_year","film_id"],kind="stable").reset_index(drop=True), audit


def runtime_band_series_v01(s: pd.Series) -> pd.Categorical:
    x=pd.to_numeric(s,errors="coerce")
    labels=[b[0] for b in RUNTIME_BANDS]; bins=[-np.inf,80,90,100,110,120,135,150,180,np.inf]
    return pd.cut(x,bins=bins,labels=labels,right=False,ordered=True)


def _summary(d: pd.DataFrame) -> dict:
    return {"film_count":int(len(d)),"runtime_mean":float(d.runtime_minutes_primary.mean()),"runtime_median":float(d.runtime_minutes_primary.median()),
            "runtime_q25":float(d.runtime_minutes_primary.quantile(.25)),"runtime_q75":float(d.runtime_minutes_primary.quantile(.75)),
            "critic_mean":float(d.critic_score.mean()),"critic_median":float(d.critic_score.median()),
            "audience_mean":float(d.audience_score.mean()),"audience_median":float(d.audience_score.median()),
            "gap_mean":float(d.score_gap.mean()),"gap_median":float(d.score_gap.median())}


def runtime_coverage_provenance_v01(frame: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for dec,d in frame.groupby("release_decade",sort=True):
        rec={"release_decade":int(dec),"is_partial_decade":bool(dec==2020),"all_films":int(len(d)),"runtime_complete":int(d.runtime_available.sum())}
        rec["runtime_missing"]=rec["all_films"]-rec["runtime_complete"]; rec["runtime_coverage"]=rec["runtime_complete"]/rec["all_films"]
        for src,n in d.loc[d.runtime_available,"runtime_primary_source"].value_counts().items(): rec[f"runtime_source_{src}_rows"]=int(n)
        rows.append(rec)
    return pd.DataFrame(rows).fillna(0)


def annual_runtime_trends_v01(frame: pd.DataFrame, *, rolling_years:int=5) -> pd.DataFrame:
    rows=[]
    for y in sorted(frame.release_year.unique()):
        d=frame[(frame.release_year==y)&frame.runtime_available]
        start=max(int(frame.release_year.min()),int(y)-rolling_years+1); w=frame[frame.release_year.between(start,y)&frame.runtime_available]
        rows.append({"release_year":int(y),"is_partial_snapshot_year":bool(y==2023),"film_count":int(len(d)),"runtime_mean":d.runtime_minutes_primary.mean(),"runtime_median":d.runtime_minutes_primary.median(),
                     "trailing_5y_film_count":int(len(w)),"trailing_5y_runtime_mean":w.runtime_minutes_primary.mean(),"trailing_5y_runtime_median":w.runtime_minutes_primary.median()})
    return pd.DataFrame(rows)


def decade_runtime_trends_v01(frame: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for dec,d0 in frame.groupby("release_decade",sort=True):
        d=d0[d0.runtime_available]
        rec={"release_decade":int(dec),"is_partial_decade":bool(dec==2020),"all_films":int(len(d0)),"runtime_complete":int(len(d)),"runtime_coverage":float(len(d)/len(d0))}
        rec.update(_summary(d) if len(d) else {})
        rows.append(rec)
    return pd.DataFrame(rows)


def runtime_band_reception_v01(frame: pd.DataFrame) -> pd.DataFrame:
    d=frame[frame.runtime_available].copy(); d["runtime_band"]=runtime_band_series_v01(d.runtime_minutes_primary)
    rows=[]
    for band in [x[0] for x in RUNTIME_BANDS]:
        g=d[d.runtime_band.astype(str)==band]
        rec={"runtime_band":band}; rec.update(_summary(g) if len(g) else {"film_count":0})
        rows.append(rec)
    return pd.DataFrame(rows)


def runtime_band_decade_reception_v01(frame: pd.DataFrame) -> pd.DataFrame:
    d=frame[frame.runtime_available].copy(); d["runtime_band"]=runtime_band_series_v01(d.runtime_minutes_primary)
    rows=[]
    for dec in sorted(frame.release_decade.unique()):
        for band in [x[0] for x in RUNTIME_BANDS]:
            g=d[(d.release_decade==dec)&(d.runtime_band.astype(str)==band)]
            rec={"release_decade":int(dec),"is_partial_decade":bool(dec==2020),"runtime_band":band}; rec.update(_summary(g) if len(g) else {"film_count":0})
            rows.append(rec)
    return pd.DataFrame(rows)


def _rho(x:pd.Series,y:pd.Series)->float:
    z=pd.DataFrame({"x":pd.to_numeric(x,errors="coerce"),"y":pd.to_numeric(y,errors="coerce")}).dropna()
    return float(z.x.corr(z.y,method="spearman")) if len(z)>=3 else np.nan


def runtime_score_correlations_v01(frame: pd.DataFrame) -> pd.DataFrame:
    d=frame[frame.runtime_available]
    rows=[]
    scopes=[("overall",None,d)]+[("decade",int(dec),g) for dec,g in d.groupby("release_decade",sort=True)]
    for scope,dec,g in scopes:
        for outcome in ["critic_score","audience_score","score_gap"]:
            rows.append({"scope":scope,"release_decade":dec,"outcome":outcome,"n":int(len(g)),"spearman_rho":_rho(g.runtime_minutes_primary,g[outcome]),"is_partial_decade":bool(dec==2020) if dec is not None else False})
    return pd.DataFrame(rows)


def within_decade_runtime_quartile_reception_v01(frame: pd.DataFrame) -> pd.DataFrame:
    d=frame[frame.runtime_available].copy(); rows=[]
    for dec,g0 in d.groupby("release_decade",sort=True):
        g=g0.copy()
        try: g["runtime_quartile"]=pd.qcut(g.runtime_minutes_primary.rank(method="first"),4,labels=["Q1_shortest","Q2","Q3","Q4_longest"])
        except ValueError: continue
        for q,gq in g.groupby("runtime_quartile",observed=True,sort=False):
            rec={"release_decade":int(dec),"is_partial_decade":bool(dec==2020),"runtime_quartile":str(q)}; rec.update(_summary(gq)); rows.append(rec)
    return pd.DataFrame(rows)


def genre_runtime_correlations_v01(frame:pd.DataFrame, *, min_support:int=100)->pd.DataFrame:
    d=frame[frame.runtime_available]; rows=[]
    for genre,g in d.groupby("genre_primary_rt",sort=True):
        if len(g)<min_support: continue
        rows.append({"primary_genre":str(genre),"n":int(len(g)),"runtime_median":float(g.runtime_minutes_primary.median()),
                     "rho_runtime_critic":_rho(g.runtime_minutes_primary,g.critic_score),"rho_runtime_audience":_rho(g.runtime_minutes_primary,g.audience_score),"rho_runtime_gap":_rho(g.runtime_minutes_primary,g.score_gap)})
    return pd.DataFrame(rows).sort_values(["rho_runtime_gap","primary_genre"],kind="stable").reset_index(drop=True)
