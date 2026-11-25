from __future__ import annotations

import math
import re
import sqlite3
import tempfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal, mannwhitneyu, spearmanr
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

PHASE6A_V01_VERSION = "post_outcome_critic_review_language_analysis_v0.1"
ANALYSIS_STATUS = "post_outcome_explanatory_descriptive_critical_discourse_analysis"
GROUP_ORDER = ["critic_higher", "similar_reception", "audience_higher"]

TOKEN_RE = re.compile(r"\b[a-zA-Z][a-zA-Z'’-]*\b")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

POSITIVE_WORDS = [
    "excellent", "great", "superb", "wonderful", "moving", "smart", "engaging",
    "beautiful", "compelling", "powerful", "inventive", "memorable", "delightful",
    "impressive", "masterful", "brilliant", "effective", "charming", "funny",
]
NEGATIVE_WORDS = [
    "bad", "weak", "boring", "dull", "messy", "predictable", "overlong", "tedious",
    "generic", "unfunny", "forgettable", "derivative", "bland", "awful", "worst",
    "confusing", "lifeless", "sluggish", "shallow",
]
UNCERTAINTY_WORDS = [
    "perhaps", "maybe", "arguably", "seems", "seem", "appears", "apparently", "possibly",
    "somewhat", "roughly", "likely", "unlikely", "might", "could",
]
INTENSIFIER_WORDS = [
    "very", "extremely", "deeply", "highly", "utterly", "completely", "absolutely",
    "incredibly", "remarkably", "particularly", "especially", "truly", "really",
]
AUDIENCE_ORIENTATION = [
    "audience", "audiences", "crowd", "crowds", "crowd-pleasing", "crowd pleasing",
    "entertaining", "entertainment", "fun", "fans", "fan", "accessible", "commercial",
    "mainstream", "popcorn",
]
PRESTIGE_ORIENTATION = [
    "art", "arthouse", "art house", "festival", "cannes", "venice", "sundance", "award",
    "awards", "oscar", "prestige", "auteur", "cinema", "cinematic", "masterpiece",
]

LEGACY_THEME_KEYWORDS: dict[str, list[str]] = {
    "prestige_awards": ["oscar", "award", "festival", "cannes", "venice", "sundance", "prestige", "arthouse", "art house"],
    "blockbuster_spectacle": ["blockbuster", "spectacle", "action-packed", "action packed", "explosive", "franchise", "sequel", "superhero", "cgi", "effects", "set piece"],
    "acting_performance": ["acting", "actor", "actors", "actress", "performance", "performances", "cast", "chemistry", "charisma", "star power"],
    "writing_story": ["plot", "story", "narrative", "script", "screenplay", "premise", "ending", "twist", "writing"],
    "emotion_heart": ["emotional", "emotion", "moving", "touching", "heart", "heartfelt", "tearjerker", "affecting", "sentimental"],
    "humor_fun": ["funny", "humor", "humour", "comedy", "hilarious", "laughs", "entertaining", "fun", "crowd-pleasing", "crowd pleasing"],
    "pacing_structure": ["pacing", "paced", "slow", "sluggish", "drag", "drags", "too long", "brisk", "tight", "messy", "overlong"],
    "visual_style": ["visual", "visuals", "cinematography", "camera", "shot", "shots", "framing", "style", "stylish", "production design", "imagery"],
    "music_sound": ["soundtrack", "score", "music", "songs", "sound design", "audio"],
    "violence_darkness": ["dark", "bleak", "grim", "violent", "disturbing", "brutal", "harsh", "unsettling"],
    "family_accessible": ["family", "kids", "children", "accessible", "wholesome", "uplifting", "crowd-friendly", "crowd friendly"],
    "fan_ip_nostalgia": ["fans", "fan service", "nostalgia", "adaptation", "based on", "comic book", "video game", "beloved", "iconic"],
}


def _compile_phrase_pattern(items: Iterable[str]) -> re.Pattern:
    parts = []
    for item in sorted({str(x).strip().casefold() for x in items if str(x).strip()}, key=len, reverse=True):
        escaped = re.escape(item).replace(r"\ ", r"\s+")
        parts.append(rf"(?<!\w){escaped}(?!\w)")
    if not parts:
        return re.compile(r"(?!x)x")
    return re.compile("(?:" + "|".join(parts) + ")", flags=re.IGNORECASE)


LEXICON_PATTERNS = {
    "positive": _compile_phrase_pattern(POSITIVE_WORDS),
    "negative": _compile_phrase_pattern(NEGATIVE_WORDS),
    "uncertainty": _compile_phrase_pattern(UNCERTAINTY_WORDS),
    "intensifier": _compile_phrase_pattern(INTENSIFIER_WORDS),
    "audience_orientation": _compile_phrase_pattern(AUDIENCE_ORIENTATION),
    "prestige_orientation": _compile_phrase_pattern(PRESTIGE_ORIENTATION),
}
THEME_PATTERNS = {name: _compile_phrase_pattern(words) for name, words in LEGACY_THEME_KEYWORDS.items()}


def bh_adjust(p_values: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(p_values), dtype=float)
    out = np.full(len(p), np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return out
    pv = p[valid]
    order = np.argsort(pv, kind="stable")
    ranked = pv[order]
    m = len(ranked)
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    unsorted = np.empty(m)
    unsorted[order] = adj
    out[np.where(valid)[0]] = unsorted
    return out


def holm_adjust(p_values: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(p_values), dtype=float)
    out = np.full(len(p), np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return out
    pv = p[valid]
    order = np.argsort(pv, kind="stable")
    ranked = pv[order]
    m = len(ranked)
    adj = np.maximum.accumulate((m - np.arange(m)) * ranked)
    adj = np.clip(adj, 0, 1)
    unsorted = np.empty(m)
    unsorted[order] = adj
    out[np.where(valid)[0]] = unsorted
    return out


def validate_phase6a_handoff_v01(phase5e_summary: dict, phase5e_compliance: dict) -> None:
    if int(phase5e_summary.get("estimator_model_fits_performed", -1)) != 0:
        raise ValueError("Phase 6A requires Phase 5E reporting closeout with zero estimator fits")
    if bool(phase5e_summary.get("retuning_or_reselection_performed")):
        raise ValueError("Phase 6A cannot follow a reopened Phase 5 model-development process")
    if phase5e_summary.get("model_v2_overall_conclusion") != "modest_task_specific_refinement_not_decisive_breakthrough":
        raise ValueError("Phase 6A requires the evidence-proportional frozen Model V2 conclusion")
    if bool(phase5e_summary.get("new_independent_v2_test_claim_from_2019_2023_allowed")):
        raise ValueError("Phase 6A requires continued recognition that 2019-2023 is not a new independent V2 test")
    forbidden = [
        "phase5e_candidate_reselection_performed", "phase5e_hyperparameter_retuning_performed",
        "phase5e_threshold_or_calibration_tuning_performed", "phase5c_frozen_v2_specifications_modified",
        "phase2c_model_v1_results_modified",
    ]
    for key in forbidden:
        if bool(phase5e_compliance.get(key)):
            raise ValueError(f"Phase 6A found forbidden Phase 5E modeling action: {key}")


def _normalize_top_critic(value) -> int:
    if pd.isna(value):
        return 0
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    return int(str(value).strip().casefold() == "true")


def aggregate_review_text_for_films_v01(
    csv_path: str | Path,
    *,
    film_ids: Iterable[str],
    chunksize: int = 100_000,
    temp_db_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Deduplicate reviewId rows and aggregate reviewText to one document per film.

    Conflicting repeated review IDs fail. Only critic review text is retained for language analysis;
    plot/synopsis/critics-consensus fields are never read by this function.
    """
    from dmc_thesis.reviews import RAW_REVIEW_COLUMNS, validate_review_schema

    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    header = pd.read_csv(csv_path, nrows=0)
    validate_review_schema(header.columns)
    wanted = {str(x) for x in film_ids}
    if not wanted:
        raise ValueError("Phase 6A requires a nonempty film-id universe")

    owns_temp = temp_db_path is None
    if owns_temp:
        tmp = tempfile.NamedTemporaryFile(prefix="phase6a_reviews_", suffix=".sqlite", delete=False)
        tmp.close(); db_path = Path(tmp.name)
    else:
        db_path = Path(temp_db_path)
        if db_path.exists():
            db_path.unlink()

    con = None
    raw_rows = 0
    corpus_rows = 0
    nonempty_corpus_rows = 0
    try:
        con = sqlite3.connect(db_path)
        cur = con.cursor()
        cur.executescript("""
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        PRAGMA temp_store=MEMORY;
        CREATE TABLE reviews (
          review_id TEXT PRIMARY KEY,
          film_id TEXT NOT NULL,
          review_text TEXT,
          is_top_critic INTEGER NOT NULL,
          critic_name TEXT,
          publication_name TEXT,
          conflict INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX idx_reviews_film_id ON reviews(film_id);
        """)
        sql = """
        INSERT INTO reviews(review_id,film_id,review_text,is_top_critic,critic_name,publication_name)
        VALUES(?,?,?,?,?,?)
        ON CONFLICT(review_id) DO UPDATE SET
          conflict = CASE WHEN
            COALESCE(reviews.film_id,'') != COALESCE(excluded.film_id,'') OR
            COALESCE(reviews.review_text,'') != COALESCE(excluded.review_text,'') OR
            reviews.is_top_critic != excluded.is_top_critic OR
            COALESCE(reviews.critic_name,'') != COALESCE(excluded.critic_name,'') OR
            COALESCE(reviews.publication_name,'') != COALESCE(excluded.publication_name,'')
          THEN 1 ELSE reviews.conflict END
        """
        usecols = ["id", "reviewId", "criticName", "isTopCritic", "publicatioName", "reviewText"]
        for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=chunksize, low_memory=False):
            raw_rows += len(chunk)
            chunk["id"] = chunk["id"].astype("string")
            chunk = chunk.loc[chunk["id"].isin(wanted)].copy()
            corpus_rows += len(chunk)
            if chunk.empty:
                continue
            chunk["reviewText"] = chunk["reviewText"].fillna("").astype(str).str.strip()
            nonempty_corpus_rows += int(chunk["reviewText"].ne("").sum())
            rows = []
            for r in chunk.itertuples(index=False):
                rid = str(r.reviewId).strip()
                if not rid or rid.casefold() == "nan":
                    raise ValueError("Phase 6A encountered a missing reviewId in an in-corpus review row")
                rows.append((
                    rid, str(r.id), str(r.reviewText), _normalize_top_critic(r.isTopCritic),
                    None if pd.isna(r.criticName) else str(r.criticName),
                    None if pd.isna(r.publicatioName) else str(r.publicatioName),
                ))
            cur.executemany(sql, rows)
            con.commit()

        conflicting = int(cur.execute("SELECT COUNT(*) FROM reviews WHERE conflict=1").fetchone()[0])
        if conflicting:
            examples = cur.execute("SELECT review_id FROM reviews WHERE conflict=1 LIMIT 10").fetchall()
            raise ValueError(f"Phase 6A found {conflicting} conflicting repeated reviewId values; examples={examples}")
        distinct = int(cur.execute("SELECT COUNT(*) FROM reviews").fetchone()[0])

        # Aggregate in Python after deterministic ordering by film and review ID.
        rows = cur.execute("""
        SELECT film_id, review_id, review_text, is_top_critic, critic_name, publication_name
        FROM reviews ORDER BY film_id, review_id
        """).fetchall()
        records = []
        current = None
        all_texts: list[str] = []
        top_texts: list[str] = []
        critics: set[str] = set(); pubs: set[str] = set()
        review_n = top_n = 0

        def flush():
            if current is None:
                return
            records.append({
                "film_id": current,
                "archived_review_rows_distinct": review_n,
                "nonempty_review_text_count": len(all_texts),
                "nonempty_top_critic_review_text_count": len(top_texts),
                "distinct_critic_count_text_corpus": len(critics),
                "distinct_publication_count_text_corpus": len(pubs),
                "all_review_text": " ".join(all_texts),
                "top_critic_review_text": " ".join(top_texts),
            })

        for film_id, review_id, text, is_top, critic, pub in rows:
            if film_id != current:
                flush(); current = film_id; all_texts = []; top_texts = []; critics = set(); pubs = set(); review_n = top_n = 0
            review_n += 1
            if critic: critics.add(str(critic))
            if pub: pubs.add(str(pub))
            txt = (text or "").strip()
            if txt:
                all_texts.append(txt)
                if int(is_top):
                    top_texts.append(txt)
                    top_n += 1
        flush()
        out = pd.DataFrame(records)
        if len(out):
            out = out.sort_values("film_id", kind="stable").reset_index(drop=True)
        audit = {
            "raw_review_rows_scanned": int(raw_rows),
            "raw_review_rows_matching_thesis_film_ids": int(corpus_rows),
            "raw_nonempty_review_rows_matching_thesis_film_ids": int(nonempty_corpus_rows),
            "distinct_in_corpus_review_ids": int(distinct),
            "redundant_in_corpus_review_rows": int(corpus_rows - distinct),
            "conflicting_repeated_review_ids": 0,
            "films_with_any_archived_review_row": int(len(out)),
            "films_with_nonempty_review_text": int(out["nonempty_review_text_count"].gt(0).sum()) if len(out) else 0,
            "films_with_nonempty_top_critic_review_text": int(out["nonempty_top_critic_review_text_count"].gt(0).sum()) if len(out) else 0,
        }
        return out, audit
    finally:
        if con is not None:
            con.close()
        if owns_temp and db_path.exists():
            db_path.unlink()


def _count_matches(pattern: re.Pattern, text: str) -> int:
    return sum(1 for _ in pattern.finditer(text))


def review_language_features_for_text_v01(text: str) -> dict[str, float]:
    text = "" if text is None else str(text)
    tokens = [x.casefold().replace("’", "'") for x in TOKEN_RE.findall(text)]
    n = len(tokens)
    unique_n = len(set(tokens))
    sentences = [s.strip() for s in SENTENCE_RE.split(text.strip()) if s.strip()] if text.strip() else []
    sentence_n = len(sentences)
    denom = n / 1000.0 if n else np.nan
    lower = text.casefold().replace("’", "'")
    counts = {name: _count_matches(pattern, lower) for name, pattern in LEXICON_PATTERNS.items()}
    out: dict[str, float] = {
        "review_word_count": float(n),
        "unique_word_count": float(unique_n),
        "lexical_diversity_guiraud": float(unique_n / math.sqrt(n)) if n else np.nan,
        "avg_word_length": float(np.mean([len(t) for t in tokens])) if n else np.nan,
        "sentence_count": float(sentence_n),
        "avg_sentence_length_words": float(n / sentence_n) if sentence_n else np.nan,
        "exclamation_per_1000_words": float(text.count("!") / denom) if n else np.nan,
        "question_per_1000_words": float(text.count("?") / denom) if n else np.nan,
    }
    for name, count in counts.items():
        out[f"{name}_rate_per_1000_words"] = float(count / denom) if n else np.nan
    out["sentiment_balance_per_1000_words"] = (
        out["positive_rate_per_1000_words"] - out["negative_rate_per_1000_words"] if n else np.nan
    )
    for name, pattern in THEME_PATTERNS.items():
        count = _count_matches(pattern, lower)
        out[f"theme_{name}_count"] = float(count)
        out[f"theme_{name}_rate_per_1000_words"] = float(count / denom) if n else np.nan
        out[f"theme_{name}_present"] = bool(count > 0)
    return out


def build_film_level_language_features_v01(
    film_text: pd.DataFrame,
    outcomes: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    required_text = {"film_id", "nonempty_review_text_count", "nonempty_top_critic_review_text_count", "all_review_text", "top_critic_review_text"}
    if missing := required_text - set(film_text.columns):
        raise ValueError(f"Phase 6A film-text table missing columns: {sorted(missing)}")
    required_out = {"film_id", "critic_score", "audience_score", "score_gap", "gap_direction_class"}
    if missing := required_out - set(outcomes.columns):
        raise ValueError(f"Phase 6A outcomes missing columns: {sorted(missing)}")
    required_meta = {"film_id", "title", "release_date_us_rt"}
    if missing := required_meta - set(metadata.columns):
        raise ValueError(f"Phase 6A metadata missing columns: {sorted(missing)}")
    if outcomes["film_id"].duplicated().any() or metadata["film_id"].duplicated().any() or film_text["film_id"].duplicated().any():
        raise ValueError("Phase 6A input tables must be one row per film_id")
    base = metadata[["film_id", "title", "release_date_us_rt"]].merge(outcomes[list(required_out)], on="film_id", how="inner", validate="one_to_one")
    base = base.merge(film_text, on="film_id", how="left", validate="one_to_one")
    for col in ["nonempty_review_text_count", "nonempty_top_critic_review_text_count", "archived_review_rows_distinct", "distinct_critic_count_text_corpus", "distinct_publication_count_text_corpus"]:
        if col in base:
            base[col] = pd.to_numeric(base[col], errors="coerce").fillna(0).astype(int)
    base["all_review_text"] = base["all_review_text"].fillna("").astype(str)
    base["top_critic_review_text"] = base["top_critic_review_text"].fillna("").astype(str)
    base["release_date_us_rt"] = pd.to_datetime(base["release_date_us_rt"], errors="raise")
    base["release_year"] = base["release_date_us_rt"].dt.year.astype(int)
    rows = []
    for r in base.itertuples(index=False):
        common = {c: getattr(r, c) for c in base.columns if c not in {"all_review_text", "top_critic_review_text"}}
        allf = review_language_features_for_text_v01(getattr(r, "all_review_text"))
        topf = review_language_features_for_text_v01(getattr(r, "top_critic_review_text"))
        row = dict(common)
        row.update({f"all_{k}": v for k, v in allf.items()})
        row.update({f"top_{k}": v for k, v in topf.items()})
        rows.append(row)
    return pd.DataFrame(rows).sort_values("film_id", kind="stable").reset_index(drop=True)


def numeric_feature_columns_v01(prefix: str = "all_") -> list[str]:
    cols = [
        "review_word_count", "unique_word_count", "lexical_diversity_guiraud", "avg_word_length",
        "sentence_count", "avg_sentence_length_words", "exclamation_per_1000_words", "question_per_1000_words",
        "positive_rate_per_1000_words", "negative_rate_per_1000_words", "uncertainty_rate_per_1000_words",
        "intensifier_rate_per_1000_words", "audience_orientation_rate_per_1000_words",
        "prestige_orientation_rate_per_1000_words", "sentiment_balance_per_1000_words",
    ]
    cols.extend([f"theme_{name}_rate_per_1000_words" for name in LEGACY_THEME_KEYWORDS])
    return [prefix + c for c in cols]


def omnibus_language_tests_v01(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    rows = []
    for col in feature_cols:
        if col not in df:
            continue
        arrays = []
        stats = {}
        for group in GROUP_ORDER:
            vals = pd.to_numeric(df.loc[df["gap_direction_class"].astype(str).eq(group), col], errors="coerce").dropna().to_numpy(float)
            arrays.append(vals)
            stats[f"{group}_n"] = len(vals)
            stats[f"{group}_mean"] = float(np.mean(vals)) if len(vals) else np.nan
            stats[f"{group}_median"] = float(np.median(vals)) if len(vals) else np.nan
        if any(len(a) == 0 for a in arrays):
            H = p = eps = np.nan
        elif np.unique(np.concatenate(arrays)).size <= 1:
            # scipy.stats.kruskal raises when every observed value is identical.
            # In that degenerate case the exact descriptive conclusion is no
            # between-group difference.
            H, p, eps = 0.0, 1.0, 0.0
        else:
            H, p = kruskal(*arrays)
            n = sum(map(len, arrays)); k = 3
            eps = max((float(H) - k + 1) / (n - k), 0.0) if n > k else np.nan
        rows.append({"feature": col, "test": "kruskal_wallis", "statistic": float(H) if np.isfinite(H) else np.nan, "p_value": float(p) if np.isfinite(p) else np.nan, "effect_size_epsilon_sq": eps, **stats})
    out = pd.DataFrame(rows)
    if len(out):
        out["fdr_bh_q"] = bh_adjust(out["p_value"])
        out = out.sort_values(["effect_size_epsilon_sq", "p_value", "feature"], ascending=[False, True, True], kind="stable").reset_index(drop=True)
    return out


def pairwise_language_tests_v01(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    rows = []
    pairs = [(GROUP_ORDER[0], GROUP_ORDER[1]), (GROUP_ORDER[0], GROUP_ORDER[2]), (GROUP_ORDER[1], GROUP_ORDER[2])]
    for col in feature_cols:
        if col not in df:
            continue
        for a, b in pairs:
            x = pd.to_numeric(df.loc[df["gap_direction_class"].astype(str).eq(a), col], errors="coerce").dropna().to_numpy(float)
            y = pd.to_numeric(df.loc[df["gap_direction_class"].astype(str).eq(b), col], errors="coerce").dropna().to_numpy(float)
            if len(x) == 0 or len(y) == 0:
                U = p = rb = np.nan
            else:
                U, p = mannwhitneyu(x, y, alternative="two-sided")
                rb = (2.0 * float(U) / (len(x) * len(y))) - 1.0
            rows.append({"feature": col, "group_a": a, "group_b": b, "n_a": len(x), "n_b": len(y), "mean_a": float(np.mean(x)) if len(x) else np.nan, "mean_b": float(np.mean(y)) if len(y) else np.nan, "mean_a_minus_b": float(np.mean(x)-np.mean(y)) if len(x) and len(y) else np.nan, "mann_whitney_u": float(U) if np.isfinite(U) else np.nan, "p_value": float(p) if np.isfinite(p) else np.nan, "rank_biserial_correlation_a_over_b": rb})
    out = pd.DataFrame(rows)
    if len(out):
        out["holm_q_within_all_pairwise_tests"] = holm_adjust(out["p_value"])
        out = out.sort_values(["holm_q_within_all_pairwise_tests", "feature", "group_a", "group_b"], kind="stable").reset_index(drop=True)
    return out


def score_gap_correlations_v01(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    rows = []
    gap = pd.to_numeric(df["score_gap"], errors="coerce")
    for col in feature_cols:
        if col not in df: continue
        x = pd.to_numeric(df[col], errors="coerce")
        mask = x.notna() & gap.notna()
        if int(mask.sum()) < 3 or x.loc[mask].nunique() < 2:
            rho = p = np.nan
        else:
            rho, p = spearmanr(x.loc[mask], gap.loc[mask])
        rows.append({"feature": col, "n": int(mask.sum()), "spearman_rho_with_audience_minus_critic_gap": float(rho) if np.isfinite(rho) else np.nan, "p_value": float(p) if np.isfinite(p) else np.nan})
    out = pd.DataFrame(rows)
    if len(out):
        out["fdr_bh_q"] = bh_adjust(out["p_value"])
        out = out.sort_values(["fdr_bh_q", "feature"], kind="stable").reset_index(drop=True)
    return out


def theme_presence_tests_v01(df: pd.DataFrame, prefix: str = "all_") -> pd.DataFrame:
    rows=[]
    for theme in LEGACY_THEME_KEYWORDS:
        col = f"{prefix}theme_{theme}_present"
        if col not in df: continue
        tab = pd.crosstab(df[col].astype(bool), df["gap_direction_class"].astype(str)).reindex(index=[False,True], columns=GROUP_ORDER, fill_value=0)
        values = tab.to_numpy()
        if values.sum() == 0 or (tab.sum(axis=0)==0).any():
            chi=p=v=np.nan
        elif (tab.sum(axis=1)==0).any():
            # Theme presence is constant (always absent or always present) across
            # the analyzed films. There is no between-group association to
            # estimate, so record the exact null rather than asking scipy to
            # evaluate a contingency table with a zero expected row.
            chi, p, v = 0.0, 1.0, 0.0
        else:
            chi,p,_,_=chi2_contingency(tab)
            n=values.sum(); denom=min(tab.shape[0]-1, tab.shape[1]-1)
            v=math.sqrt(float(chi)/(n*denom)) if denom>0 and n>0 else np.nan
        row={"theme":theme,"test":"chi_square_presence","chi2_statistic":float(chi) if np.isfinite(chi) else np.nan,"p_value":float(p) if np.isfinite(p) else np.nan,"cramers_v":v}
        for group in GROUP_ORDER:
            vals=df.loc[df["gap_direction_class"].astype(str).eq(group),col].astype(bool)
            row[f"{group}_n"]=len(vals); row[f"{group}_presence_rate"]=float(vals.mean()) if len(vals) else np.nan
        rows.append(row)
    out=pd.DataFrame(rows)
    if len(out):
        out["fdr_bh_q"]=bh_adjust(out["p_value"])
        out=out.sort_values(["cramers_v","p_value","theme"],ascending=[False,True,True],kind="stable").reset_index(drop=True)
    return out


def ngram_discovery_and_replication_v01(
    film_docs: pd.DataFrame,
    *,
    discovery_end_year: int = 2014,
    replication_start_year: int = 2015,
    min_df: int = 25,
    max_df: float = 0.80,
    max_features: int = 25_000,
    discovery_q: float = 0.01,
    replication_q: float = 0.05,
    min_prevalence_diff: float = 0.03,
) -> tuple[pd.DataFrame,pd.DataFrame,dict]:
    required={"film_id","release_year","gap_direction_class","all_review_text","nonempty_review_text_count"}
    if missing:=required-set(film_docs.columns): raise ValueError(f"Phase 6A n-gram docs missing: {sorted(missing)}")
    disc=film_docs.loc[(film_docs["release_year"]<=discovery_end_year)&film_docs["gap_direction_class"].isin(GROUP_ORDER)].copy()
    repl=film_docs.loc[(film_docs["release_year"]>=replication_start_year)&film_docs["gap_direction_class"].isin(GROUP_ORDER)].copy()
    if len(disc)<3 or len(repl)<3: raise ValueError("Phase 6A n-gram discovery/replication periods are too small")
    vec=CountVectorizer(stop_words="english",ngram_range=(1,2),binary=True,min_df=min_df,max_df=max_df,max_features=max_features,dtype=np.uint8)
    X=vec.fit_transform(disc["all_review_text"].fillna("").astype(str)); terms=np.asarray(vec.get_feature_names_out())
    drows=[]
    for j,term in enumerate(terms):
        present=np.asarray(X[:,j].toarray()).ravel().astype(bool)
        rates=[]
        tab=[]
        for g in GROUP_ORDER:
            mask=disc["gap_direction_class"].astype(str).eq(g).to_numpy()
            yes=int((present&mask).sum()); no=int(mask.sum()-yes); tab.append([no,yes]); rates.append(yes/int(mask.sum()) if mask.sum() else np.nan)
        arr=np.asarray(tab).T  # presence state x group
        try:
            chi,p,_,_=chi2_contingency(arr)
            n=arr.sum(); v=math.sqrt(float(chi)/n) if n else np.nan
        except ValueError:
            chi=p=v=np.nan
        max_i=int(np.nanargmax(rates)); min_i=int(np.nanargmin(rates)); diff=float(rates[max_i]-rates[min_i])
        drows.append({"term":term,"discovery_document_frequency":int(present.sum()),"discovery_chi2":float(chi) if np.isfinite(chi) else np.nan,"discovery_p_value":float(p) if np.isfinite(p) else np.nan,"discovery_cramers_v":v,"discovery_max_group":GROUP_ORDER[max_i],"discovery_min_group":GROUP_ORDER[min_i],"discovery_prevalence_diff":diff,**{f"discovery_{g}_prevalence":rates[i] for i,g in enumerate(GROUP_ORDER)}})
    ddf=pd.DataFrame(drows); ddf["discovery_fdr_bh_q"]=bh_adjust(ddf["discovery_p_value"])
    ddf["passes_discovery_gate"]=(ddf["discovery_fdr_bh_q"]<=discovery_q)&(ddf["discovery_prevalence_diff"]>=min_prevalence_diff)
    ddf=ddf.sort_values(["passes_discovery_gate","discovery_cramers_v","discovery_fdr_bh_q","term"],ascending=[False,False,True,True],kind="stable").reset_index(drop=True)
    candidates=ddf.loc[ddf["passes_discovery_gate"],"term"].tolist()
    rrows=[]
    if candidates:
        rv=CountVectorizer(vocabulary={t:i for i,t in enumerate(candidates)},ngram_range=(1,2),binary=True,dtype=np.uint8)
        RX=rv.transform(repl["all_review_text"].fillna("").astype(str))
        for j,term in enumerate(candidates):
            present=np.asarray(RX[:,j].toarray()).ravel().astype(bool); rates=[]; tab=[]
            for g in GROUP_ORDER:
                mask=repl["gap_direction_class"].astype(str).eq(g).to_numpy(); yes=int((present&mask).sum()); no=int(mask.sum()-yes); tab.append([no,yes]); rates.append(yes/int(mask.sum()) if mask.sum() else np.nan)
            arr=np.asarray(tab).T
            try:
                chi,p,_,_=chi2_contingency(arr); n=arr.sum(); v=math.sqrt(float(chi)/n) if n else np.nan
            except ValueError:
                chi=p=v=np.nan
            max_i=int(np.nanargmax(rates)); min_i=int(np.nanargmin(rates)); diff=float(rates[max_i]-rates[min_i])
            drow=ddf.loc[ddf["term"].eq(term)].iloc[0]
            rrows.append({"term":term,"discovery_max_group":drow["discovery_max_group"],"discovery_prevalence_diff":float(drow["discovery_prevalence_diff"]),"discovery_fdr_bh_q":float(drow["discovery_fdr_bh_q"]),"replication_document_frequency":int(present.sum()),"replication_chi2":float(chi) if np.isfinite(chi) else np.nan,"replication_p_value":float(p) if np.isfinite(p) else np.nan,"replication_cramers_v":v,"replication_max_group":GROUP_ORDER[max_i],"replication_min_group":GROUP_ORDER[min_i],"replication_prevalence_diff":diff,**{f"replication_{g}_prevalence":rates[i] for i,g in enumerate(GROUP_ORDER)}})
    rdf=pd.DataFrame(rrows)
    if len(rdf):
        rdf["replication_fdr_bh_q"]=bh_adjust(rdf["replication_p_value"])
        rdf["same_direction_as_discovery"]=rdf["replication_max_group"].astype(str).eq(rdf["discovery_max_group"].astype(str))
        rdf["temporally_replicated"]=(rdf["replication_fdr_bh_q"]<=replication_q)&rdf["same_direction_as_discovery"]
        rdf=rdf.sort_values(["temporally_replicated","replication_cramers_v","replication_fdr_bh_q","term"],ascending=[False,False,True,True],kind="stable").reset_index(drop=True)
    audit={"discovery_rows":len(disc),"replication_rows":len(repl),"vocabulary_terms":len(terms),"discovery_gate_terms":len(candidates),"temporally_replicated_terms":int(rdf["temporally_replicated"].sum()) if len(rdf) else 0}
    return ddf,rdf,audit


def tfidf_distinctive_terms_v01(film_docs: pd.DataFrame, *, discovery_end_year:int=2014, min_df:int=25, max_df:float=0.80, max_features:int=25_000, top_n:int=50)->pd.DataFrame:
    d=film_docs.loc[(film_docs["release_year"]<=discovery_end_year)&film_docs["gap_direction_class"].isin(GROUP_ORDER)].copy()
    vec=TfidfVectorizer(stop_words="english",ngram_range=(1,2),min_df=min_df,max_df=max_df,max_features=max_features,sublinear_tf=True)
    X=vec.fit_transform(d["all_review_text"].fillna("").astype(str)); terms=np.asarray(vec.get_feature_names_out())
    rows=[]
    for g in GROUP_ORDER:
        mask=d["gap_direction_class"].astype(str).eq(g).to_numpy(); other=~mask
        gm=np.asarray(X[mask].mean(axis=0)).ravel(); om=np.asarray(X[other].mean(axis=0)).ravel(); delta=gm-om
        idx=np.argsort(-delta)[:top_n]
        for rank,j in enumerate(idx,1): rows.append({"group":g,"rank":rank,"term":terms[j],"group_mean_tfidf":float(gm[j]),"other_groups_mean_tfidf":float(om[j]),"tfidf_delta":float(delta[j]),"status":"exploratory_descriptive_not_inferential"})
    return pd.DataFrame(rows)


def theme_temporal_stability_v01(df: pd.DataFrame, prefix: str="all_")->pd.DataFrame:
    eras=[("1970-1989",1970,1989),("1990-1999",1990,1999),("2000-2009",2000,2009),("2010-2018",2010,2018),("2019-2023",2019,2023)]
    rows=[]
    for label,lo,hi in eras:
        sub=df.loc[df["release_year"].between(lo,hi)].copy()
        for theme in LEGACY_THEME_KEYWORDS:
            col=f"{prefix}theme_{theme}_rate_per_1000_words"
            row={"era":label,"start_year":lo,"end_year":hi,"theme":theme}
            for g in GROUP_ORDER:
                vals=pd.to_numeric(sub.loc[sub["gap_direction_class"].astype(str).eq(g),col],errors="coerce").dropna()
                row[f"{g}_n"]=len(vals); row[f"{g}_mean_rate_per_1000_words"]=float(vals.mean()) if len(vals) else np.nan
            row["audience_higher_minus_critic_higher_mean_rate"] = row["audience_higher_mean_rate_per_1000_words"]-row["critic_higher_mean_rate_per_1000_words"] if np.isfinite(row["audience_higher_mean_rate_per_1000_words"]) and np.isfinite(row["critic_higher_mean_rate_per_1000_words"]) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def review_support_sensitivity_v01(features: pd.DataFrame, thresholds: list[int]) -> pd.DataFrame:
    rows=[]
    cols=numeric_feature_columns_v01("all_")
    for threshold in thresholds:
        sub=features.loc[features["nonempty_review_text_count"]>=threshold].copy()
        omni=omnibus_language_tests_v01(sub,cols)
        rows.append({"minimum_nonempty_reviews":threshold,"film_rows":len(sub),"critic_higher_rows":int(sub["gap_direction_class"].eq("critic_higher").sum()),"similar_reception_rows":int(sub["gap_direction_class"].eq("similar_reception").sum()),"audience_higher_rows":int(sub["gap_direction_class"].eq("audience_higher").sum()),"significant_numeric_features_fdr05":int((omni["fdr_bh_q"]<=0.05).sum()) if len(omni) else 0,"max_numeric_effect_size_epsilon_sq":float(omni["effect_size_epsilon_sq"].max()) if len(omni) else np.nan})
    return pd.DataFrame(rows)


def select_close_reading_candidates_v01(features: pd.DataFrame, *, per_group:int=6, median_slots:int=3)->pd.DataFrame:
    rows=[]
    for g in GROUP_ORDER:
        sub=features.loc[features["gap_direction_class"].astype(str).eq(g)].copy()
        if len(sub)==0: continue
        median=float(sub["score_gap"].median()); sub["distance_to_group_median_gap"]=(sub["score_gap"]-median).abs()
        first=sub.sort_values(["distance_to_group_median_gap","nonempty_review_text_count","film_id"],ascending=[True,False,True],kind="stable").head(median_slots).copy(); first["selection_reason"]="closest_to_group_median_score_gap"
        remaining=sub.loc[~sub["film_id"].isin(first["film_id"])].sort_values(["nonempty_review_text_count","distance_to_group_median_gap","film_id"],ascending=[False,True,True],kind="stable").head(max(per_group-median_slots,0)).copy(); remaining["selection_reason"]="high_review_support_additional_case"
        picked=pd.concat([first,remaining],ignore_index=True)
        for rank,r in enumerate(picked.itertuples(index=False),1): rows.append({"gap_direction_class":g,"selection_rank_within_group":rank,"selection_reason":r.selection_reason,"film_id":r.film_id,"title":r.title,"release_year":int(r.release_year),"critic_score":float(r.critic_score),"audience_score":float(r.audience_score),"score_gap":float(r.score_gap),"nonempty_review_text_count":int(r.nonempty_review_text_count),"group_median_score_gap":median})
    return pd.DataFrame(rows)
