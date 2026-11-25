from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlencode

import numpy as np
import pandas as pd

PHASE5K_V01_VERSION = "oscar_acting_event_study_enrichment_design_freeze_v0.1"
EXPECTED_FILM_ROWS = 13_180
PRIMARY_AWARD_YEAR_MIN = 1974
PRIMARY_AWARD_YEAR_MAX = 2016
PRE_YEARS = 4
WASHOUT_YEARS = 1
POST_START_OFFSET = 2
POST_END_OFFSET = 6
MIN_PRE_FILMS = 3
MIN_POST_FILMS = 3
FIRST_SHOW_NUMBER = 1
LAST_SHOW_NUMBER = 95  # 2022 eligibility year / 95th ceremony
ACADEMY_BASE_URL = "https://awardsdatabase.oscars.org/search/getresults"

CATEGORY_ALIASES = {
    "ACTOR": "actor_leading",
    "ACTOR IN A LEADING ROLE": "actor_leading",
    "ACTOR IN A SUPPORTING ROLE": "actor_supporting",
    "ACTRESS": "actress_leading",
    "ACTRESS IN A LEADING ROLE": "actress_leading",
    "ACTRESS IN A SUPPORTING ROLE": "actress_supporting",
}
CANONICAL_CATEGORIES = tuple(sorted(set(CATEGORY_ALIASES.values())))

PERSON_LINK_REQUIRED = {
    "film_id", "imdb_id", "person_id", "person_name", "credit_role", "credit_category"
}
META_REQUIRED = {"film_id", "imdb_id", "title", "release_year", "imdb_primary_title", "imdb_original_title"}

_YEAR_RE = re.compile(r"^(\d{4})(?:/\d{2,4})?\s*\((\d+)(?:st|nd|rd|th)\)$", re.I)
_CHAR_RE = re.compile(r'^\{["“](.*?)["”]\}$')
_SKIP_TOKENS = {
    "RESULTS", "NEW SEARCH", "MODIFY SEARCH", "STATISTICS", "SPEECHES", "PRINT",
    "SHARE", "HELP", "CHANGE VIEW", "COPY EMAIL", "FORMATTED LINK:", "EMBED HTML:",
}


@dataclass(frozen=True)
class Phase5KAudit:
    academy_records: int
    academy_records_primary_window: int
    resolved_person_records_primary_window: int
    resolved_event_film_records_primary_window: int
    first_win_events_primary_window: int
    primary_support_eligible_events: int
    candidate_controls: int
    eligible_controls: int
    manual_review_rows: int


class _VisibleTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tokens: list[str] = []

    def handle_data(self, data: str) -> None:
        text = " ".join(str(data).split())
        if text:
            self.tokens.append(text)


def academy_query_for_show(show_number: int, *, winners_only: bool) -> dict:
    if not (FIRST_SHOW_NUMBER <= int(show_number) <= LAST_SHOW_NUMBER):
        raise ValueError(f"Phase 5K show_number outside frozen 1..95 range: {show_number}")
    q: dict[str, object] = {
        "Sort": "3-Award Category-Chron",
        "AwardShowNumberFrom": int(show_number),
        "AwardShowNumberTo": 0,
        "Search": 30,
    }
    if winners_only:
        q["IsWinnersOnly"] = True
    return q


def academy_url_for_show(show_number: int, *, winners_only: bool) -> str:
    query = json.dumps(academy_query_for_show(show_number, winners_only=winners_only), separators=(",", ":"))
    return f"{ACADEMY_BASE_URL}?{urlencode({'query': query})}"


def canonicalize_acting_category(value: object) -> str | None:
    text = " ".join(str(value or "").upper().split())
    return CATEGORY_ALIASES.get(text)


def normalize_person_name(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).casefold()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def normalize_title(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).casefold()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def _extract_visible_tokens(html: str) -> list[str]:
    p = _VisibleTextParser()
    p.feed(html)
    out: list[str] = []
    for t in p.tokens:
        if t.upper() in _SKIP_TOKENS:
            continue
        out.append(t)
    return out


def validate_academy_html(html: str) -> None:
    text = str(html or "")
    if not text.strip():
        raise ValueError("Phase 5K Academy HTML is empty")
    if "Browser Unsupported" in text:
        raise ValueError("Phase 5K Academy page returned Browser Unsupported")
    tokens = _extract_visible_tokens(text)
    if not any(_YEAR_RE.match(t) for t in tokens):
        raise ValueError("Phase 5K Academy page lacks an award-year heading")
    if not any(canonicalize_acting_category(t) for t in tokens):
        # Some very early winners-only pages could conceivably lack acting results; the all page must not.
        raise ValueError("Phase 5K Academy page lacks recognizable acting-category markup")


def parse_academy_acting_html(html: str, *, source_show_number: int, page_kind: str) -> pd.DataFrame:
    if page_kind not in {"all", "winners"}:
        raise ValueError("Phase 5K page_kind must be 'all' or 'winners'")
    validate_academy_html(html)
    tokens = _extract_visible_tokens(html)
    current_year: int | None = None
    current_show: int | None = None
    current_category_raw: str | None = None
    current_category: str | None = None
    rows: list[dict[str, object]] = []

    for i, tok in enumerate(tokens):
        m = _YEAR_RE.match(tok)
        if m:
            current_year = int(m.group(1))
            current_show = int(m.group(2))
            current_category_raw = None
            current_category = None
            continue
        cat = canonicalize_acting_category(tok)
        if cat:
            current_category_raw = " ".join(tok.upper().split())
            current_category = cat
            continue
        if tok != "--" or current_year is None or current_category is None:
            continue
        if i < 1 or i + 1 >= len(tokens):
            continue
        nominee = tokens[i - 1].strip()
        film = tokens[i + 1].strip()
        if not nominee or not film or nominee == "--" or film == "--":
            continue
        if _YEAR_RE.match(nominee) or canonicalize_acting_category(nominee):
            continue
        character = ""
        if i + 2 < len(tokens):
            cm = _CHAR_RE.match(tokens[i + 2].strip())
            if cm:
                character = cm.group(1).strip()
        rows.append({
            "award_year": current_year,
            "academy_show_number": current_show,
            "award_category_raw": current_category_raw,
            "award_category": current_category,
            "academy_nominee_name": nominee,
            "academy_film_title": film,
            "character_name": character,
            "source_show_number": int(source_show_number),
            "source_page_kind": page_kind,
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=[
            "award_year", "academy_show_number", "award_category_raw", "award_category",
            "academy_nominee_name", "academy_film_title", "character_name",
            "source_show_number", "source_page_kind",
        ])
    out = out.drop_duplicates([
        "award_year", "award_category", "academy_nominee_name", "academy_film_title", "character_name"
    ]).sort_values([
        "award_year", "award_category", "academy_nominee_name", "academy_film_title"
    ], kind="stable").reset_index(drop=True)
    return out


def merge_nominees_and_winners_v01(all_records: pd.DataFrame, winners: pd.DataFrame) -> pd.DataFrame:
    required = {"award_year", "award_category", "academy_nominee_name", "academy_film_title"}
    for label, df in (("all", all_records), ("winners", winners)):
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Phase 5K {label} Academy records missing {sorted(missing)}")
    a = all_records.copy()
    w = winners.copy()
    for df in (a, w):
        df["nominee_name_norm"] = df["academy_nominee_name"].map(normalize_person_name)
        df["film_title_norm"] = df["academy_film_title"].map(normalize_title)
    key = ["award_year", "award_category", "nominee_name_norm", "film_title_norm"]
    if a.duplicated(key).any():
        raise ValueError("Phase 5K all-nominee registry has duplicate normalized nominee/film/category/year keys")
    if w.duplicated(key).any():
        raise ValueError("Phase 5K winners registry has duplicate normalized nominee/film/category/year keys")
    wk = w[key].drop_duplicates().assign(winner_flag=True)
    out = a.merge(wk, on=key, how="left", validate="one_to_one")
    out["winner_flag"] = out["winner_flag"].map(lambda x: bool(x) if pd.notna(x) else False).astype(bool)
    out["phase5k_version"] = PHASE5K_V01_VERSION
    return out.sort_values(key, kind="stable").reset_index(drop=True)


def verify_academy_source_manifest_v01(manifest: pd.DataFrame, *, root: Path) -> None:
    required = {"show_number", "page_kind", "relative_path", "sha256", "bytes"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Phase 5K Academy source manifest missing {sorted(missing)}")
    if manifest.duplicated(["show_number", "page_kind"]).any():
        raise ValueError("Phase 5K Academy source manifest has duplicate show/page-kind rows")
    for rec in manifest.to_dict("records"):
        path = root / str(rec["relative_path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        raw = path.read_bytes()
        observed = hashlib.sha256(raw).hexdigest()
        if observed != str(rec["sha256"]) or len(raw) != int(rec["bytes"]):
            raise ValueError(f"Phase 5K Academy source drift: {path}")


def parse_academy_source_snapshot_v01(manifest: pd.DataFrame, *, root: Path) -> pd.DataFrame:
    verify_academy_source_manifest_v01(manifest, root=root)
    all_parts: list[pd.DataFrame] = []
    win_parts: list[pd.DataFrame] = []
    for rec in manifest.sort_values(["show_number", "page_kind"]).to_dict("records"):
        path = root / str(rec["relative_path"])
        html = path.read_text(encoding="utf-8", errors="replace")
        parsed = parse_academy_acting_html(
            html, source_show_number=int(rec["show_number"]), page_kind=str(rec["page_kind"])
        )
        if str(rec["page_kind"]) == "winners":
            win_parts.append(parsed)
        else:
            all_parts.append(parsed)
    all_records = pd.concat(all_parts, ignore_index=True) if all_parts else pd.DataFrame()
    winners = pd.concat(win_parts, ignore_index=True) if win_parts else pd.DataFrame()
    if all_records.empty:
        raise ValueError("Phase 5K Academy source snapshot produced zero acting nominee records")
    all_records = all_records.drop_duplicates([
        "award_year", "award_category", "academy_nominee_name", "academy_film_title", "character_name"
    ]).reset_index(drop=True)
    winners = winners.drop_duplicates([
        "award_year", "award_category", "academy_nominee_name", "academy_film_title", "character_name"
    ]).reset_index(drop=True)
    merged = merge_nominees_and_winners_v01(all_records, winners)
    return merged


def _validate_phase1a_inputs(person_links: pd.DataFrame, metadata: pd.DataFrame, *, expected_film_rows: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing = PERSON_LINK_REQUIRED - set(person_links.columns)
    if missing:
        raise ValueError(f"Phase 5K person links missing {sorted(missing)}")
    missing = META_REQUIRED - set(metadata.columns)
    if missing:
        raise ValueError(f"Phase 5K metadata missing {sorted(missing)}")
    m = metadata.copy()
    if len(m) != expected_film_rows:
        raise ValueError(f"Phase 5K metadata requires exactly {expected_film_rows:,} rows")
    if m["film_id"].isna().any() or m["film_id"].astype(str).duplicated().any():
        raise ValueError("Phase 5K metadata film_id must be unique and non-null")
    m["film_id"] = m["film_id"].astype(str)
    m["release_year"] = pd.to_numeric(m["release_year"], errors="coerce")
    if m["release_year"].isna().any():
        raise ValueError("Phase 5K metadata release_year must be complete")
    p = person_links.copy()
    p["film_id"] = p["film_id"].astype(str)
    if not set(p["film_id"]).issubset(set(m["film_id"])):
        raise ValueError("Phase 5K person links include film IDs outside metadata universe")
    return p, m


def build_outcome_blind_crosswalk_v01(
    academy: pd.DataFrame,
    person_links: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    expected_film_rows: int = EXPECTED_FILM_ROWS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    p, m = _validate_phase1a_inputs(person_links, metadata, expected_film_rows=expected_film_rows)
    required = {"award_year", "award_category", "academy_nominee_name", "academy_film_title", "winner_flag"}
    missing = required - set(academy.columns)
    if missing:
        raise ValueError(f"Phase 5K Academy registry missing {sorted(missing)}")

    # All person-name metadata can resolve identity; acting support itself is restricted to principal_cast.
    name_map = p[["person_id", "person_name"]].dropna().drop_duplicates().copy()
    name_map["person_name_norm"] = name_map["person_name"].map(normalize_person_name)
    name_groups = name_map.groupby("person_name_norm")["person_id"].agg(lambda x: sorted(set(map(str, x))))

    acting = p[p["credit_role"].astype(str).eq("principal_cast")][["film_id", "imdb_id", "person_id", "person_name"]].drop_duplicates()
    film = m[["film_id", "imdb_id", "title", "release_year", "imdb_primary_title", "imdb_original_title"]].copy()
    af = acting.merge(film, on=["film_id", "imdb_id"], how="left", validate="many_to_one")
    for c in ["title", "imdb_primary_title", "imdb_original_title"]:
        af[f"{c}_norm"] = af[c].map(normalize_title)

    rows: list[dict[str, object]] = []
    queue_rows: list[dict[str, object]] = []
    for idx, rec in academy.reset_index(drop=True).iterrows():
        name_norm = normalize_person_name(rec["academy_nominee_name"])
        title_norm = normalize_title(rec["academy_film_title"])
        award_year = int(rec["award_year"])
        person_candidates = list(name_groups.get(name_norm, []))
        if len(person_candidates) == 1:
            person_status = "UNIQUE_FROZEN_PERSON_NAME"
            person_id = person_candidates[0]
        elif len(person_candidates) > 1:
            person_status = "AMBIGUOUS_FROZEN_PERSON_NAME"
            person_id = ""
        else:
            person_status = "PERSON_NOT_IN_PHASE1A_NAME_UNIVERSE"
            person_id = ""

        film_status = "NOT_ATTEMPTED_PERSON_UNRESOLVED"
        film_id = ""
        imdb_id = ""
        film_candidate_count = 0
        if person_id:
            cand = af[af["person_id"].astype(str).eq(person_id)].copy()
            title_mask = False
            for c in ["title_norm", "imdb_primary_title_norm", "imdb_original_title_norm"]:
                title_mask = title_mask | cand[c].eq(title_norm)
            cand = cand[title_mask & cand["release_year"].sub(award_year).abs().le(2)]
            cand = cand.drop_duplicates("film_id")
            film_candidate_count = len(cand)
            if len(cand) == 1:
                film_status = "UNIQUE_FROZEN_TITLE_YEAR_PERSON_MATCH"
                film_id = str(cand.iloc[0]["film_id"])
                imdb_id = str(cand.iloc[0]["imdb_id"])
            elif len(cand) > 1:
                film_status = "AMBIGUOUS_FROZEN_TITLE_YEAR_PERSON_MATCH"
            else:
                # Person is verified in the frozen identity universe, but the nominated title may be outside
                # the Phase 1A U.S.-theatrical backbone or need manual title/year adjudication.
                film_status = "NO_EXACT_FROZEN_EVENT_FILM_MATCH"

        row = rec.to_dict()
        row.update({
            "academy_record_id": f"P5K_A_{idx+1:05d}",
            "person_name_norm": name_norm,
            "film_title_norm": title_norm,
            "person_resolution_status": person_status,
            "person_id": person_id,
            "event_film_resolution_status": film_status,
            "film_id": film_id,
            "imdb_id": imdb_id,
            "event_film_candidate_count": int(film_candidate_count),
        })
        rows.append(row)
        if person_status != "UNIQUE_FROZEN_PERSON_NAME" or film_status != "UNIQUE_FROZEN_TITLE_YEAR_PERSON_MATCH":
            queue_rows.append({
                "academy_record_id": row["academy_record_id"],
                "award_year": award_year,
                "award_category": rec["award_category"],
                "academy_nominee_name": rec["academy_nominee_name"],
                "academy_film_title": rec["academy_film_title"],
                "winner_flag": bool(rec["winner_flag"]),
                "person_resolution_status": person_status,
                "person_id": person_id,
                "event_film_resolution_status": film_status,
                "film_candidate_count": int(film_candidate_count),
                "manual_review_needed": True,
                "manual_imdb_person_id": "",
                "manual_imdb_film_id": "",
                "manual_resolution_note": "",
            })
    crosswalk = pd.DataFrame(rows)
    queue_columns = [
        "academy_record_id", "award_year", "award_category", "academy_nominee_name",
        "academy_film_title", "winner_flag", "person_resolution_status", "person_id",
        "event_film_resolution_status", "film_candidate_count", "manual_review_needed",
        "manual_imdb_person_id", "manual_imdb_film_id", "manual_resolution_note",
    ]
    queue = pd.DataFrame(queue_rows, columns=queue_columns)
    return crosswalk, queue


def apply_manual_identity_overrides_v01(crosswalk: pd.DataFrame, overrides: pd.DataFrame | None) -> pd.DataFrame:
    out = crosswalk.copy()
    if overrides is None or overrides.empty:
        out["manual_override_applied"] = False
        return out
    required = {"academy_record_id", "manual_imdb_person_id", "manual_imdb_film_id"}
    missing = required - set(overrides.columns)
    if missing:
        raise ValueError(f"Phase 5K manual overrides missing {sorted(missing)}")
    if overrides["academy_record_id"].astype(str).duplicated().any():
        raise ValueError("Phase 5K manual overrides duplicate academy_record_id")
    ov = overrides.copy()
    ov["academy_record_id"] = ov["academy_record_id"].astype(str)
    om = ov.set_index("academy_record_id")
    out["manual_override_applied"] = False
    for i, rid in out["academy_record_id"].items():
        if str(rid) not in om.index:
            continue
        rec = om.loc[str(rid)]
        pid = str(rec.get("manual_imdb_person_id", "") or "").strip()
        fid = str(rec.get("manual_imdb_film_id", "") or "").strip()
        if pid:
            out.at[i, "person_id"] = pid
            out.at[i, "person_resolution_status"] = "MANUAL_IMDB_PERSON_OVERRIDE"
            out.at[i, "manual_override_applied"] = True
        if fid:
            out.at[i, "imdb_id"] = fid
            out.at[i, "event_film_resolution_status"] = "MANUAL_IMDB_EVENT_FILM_OVERRIDE"
            out.at[i, "manual_override_applied"] = True
    return out


def build_first_win_event_registry_v01(crosswalk: pd.DataFrame) -> pd.DataFrame:
    required = {"award_year", "award_category", "winner_flag", "person_id", "academy_record_id", "academy_nominee_name", "academy_film_title", "film_id", "imdb_id"}
    missing = required - set(crosswalk.columns)
    if missing:
        raise ValueError(f"Phase 5K crosswalk missing {sorted(missing)}")
    w = crosswalk[crosswalk["winner_flag"].astype(bool) & crosswalk["person_id"].astype(str).str.len().gt(0)].copy()
    if w.empty:
        return pd.DataFrame()
    w["award_year"] = pd.to_numeric(w["award_year"], errors="raise").astype(int)
    # Ties / same-year multiple winning records for the same person collapse to one event per person/year.
    w = w.sort_values(["person_id", "award_year", "award_category", "academy_record_id"], kind="stable")
    first_year = w.groupby("person_id")["award_year"].transform("min")
    first = w[w["award_year"].eq(first_year)].drop_duplicates(["person_id"], keep="first").copy()
    first["first_competitive_acting_win"] = True
    first["primary_full_horizon_year_eligible"] = first["award_year"].between(PRIMARY_AWARD_YEAR_MIN, PRIMARY_AWARD_YEAR_MAX)
    first["pre_start_year"] = first["award_year"] - PRE_YEARS
    first["pre_end_year"] = first["award_year"]
    first["washout_year"] = first["award_year"] + WASHOUT_YEARS
    first["post_start_year"] = first["award_year"] + POST_START_OFFSET
    first["post_end_year"] = first["award_year"] + POST_END_OFFSET
    first["event_id"] = [f"P5K_EVT_{i+1:03d}" for i in range(len(first))]
    cols = [
        "event_id", "academy_record_id", "person_id", "academy_nominee_name", "award_year", "award_category",
        "academy_film_title", "film_id", "imdb_id", "event_film_resolution_status",
        "first_competitive_acting_win", "primary_full_horizon_year_eligible",
        "pre_start_year", "pre_end_year", "washout_year", "post_start_year", "post_end_year",
    ]
    for c in cols:
        if c not in first.columns:
            first[c] = ""
    return first[cols].sort_values(["award_year", "award_category", "academy_nominee_name"], kind="stable").reset_index(drop=True)


def _acting_film_table(person_links: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    p = person_links[person_links["credit_role"].astype(str).eq("principal_cast")][["person_id", "film_id"]].drop_duplicates()
    m = metadata[["film_id", "release_year"]].copy()
    m["film_id"] = m["film_id"].astype(str)
    m["release_year"] = pd.to_numeric(m["release_year"], errors="raise").astype(int)
    p["film_id"] = p["film_id"].astype(str)
    return p.merge(m, on="film_id", how="inner", validate="many_to_one")


def add_event_support_counts_v01(events: pd.DataFrame, person_links: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return events.copy()
    af = _acting_film_table(person_links, metadata)
    rows = []
    for rec in events.to_dict("records"):
        g = af[af["person_id"].astype(str).eq(str(rec["person_id"]))].copy()
        event_fid = str(rec.get("film_id", "") or "")
        if event_fid:
            g = g[~g["film_id"].eq(event_fid)]
        pre = g[g["release_year"].between(int(rec["pre_start_year"]), int(rec["pre_end_year"]))]
        post = g[g["release_year"].between(int(rec["post_start_year"]), int(rec["post_end_year"]))]
        out = dict(rec)
        out["pre_acting_film_count"] = int(pre["film_id"].nunique())
        out["post_acting_film_count"] = int(post["film_id"].nunique())
        out["primary_support_eligible"] = bool(
            rec["primary_full_horizon_year_eligible"]
            and out["pre_acting_film_count"] >= MIN_PRE_FILMS
            and out["post_acting_film_count"] >= MIN_POST_FILMS
        )
        rows.append(out)
    return pd.DataFrame(rows)


def build_candidate_control_registry_v01(
    crosswalk: pd.DataFrame,
    events_with_support: pd.DataFrame,
    person_links: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    if events_with_support.empty:
        return pd.DataFrame()
    af = _acting_film_table(person_links, metadata)
    winners = crosswalk[crosswalk["winner_flag"].astype(bool) & crosswalk["person_id"].astype(str).str.len().gt(0)].copy()
    winners["award_year"] = pd.to_numeric(winners["award_year"], errors="raise").astype(int)
    rows: list[dict[str, object]] = []
    for event in events_with_support.to_dict("records"):
        if not bool(event["primary_full_horizon_year_eligible"]):
            continue
        pool = crosswalk[
            crosswalk["award_year"].astype(int).eq(int(event["award_year"]))
            & crosswalk["award_category"].astype(str).eq(str(event["award_category"]))
            & ~crosswalk["winner_flag"].astype(bool)
        ].copy()
        for c in pool.to_dict("records"):
            pid = str(c.get("person_id", "") or "")
            person_resolved = bool(pid)
            prior = False
            window_win = False
            if person_resolved:
                wy = winners[winners["person_id"].astype(str).eq(pid)]["award_year"]
                prior = bool((wy <= int(event["award_year"])).any())
                window_win = bool(((wy > int(event["award_year"])) & (wy <= int(event["post_end_year"]))).any())
            g = af[af["person_id"].astype(str).eq(pid)].copy() if person_resolved else af.iloc[0:0].copy()
            control_fid = str(c.get("film_id", "") or "")
            if control_fid:
                g = g[~g["film_id"].eq(control_fid)]
            pre = g[g["release_year"].between(int(event["pre_start_year"]), int(event["pre_end_year"]))]
            post = g[g["release_year"].between(int(event["post_start_year"]), int(event["post_end_year"]))]
            pre_n = int(pre["film_id"].nunique())
            post_n = int(post["film_id"].nunique())
            contaminated = bool(prior or window_win)
            support_ok = bool(pre_n >= MIN_PRE_FILMS and post_n >= MIN_POST_FILMS)
            rows.append({
                "event_id": event["event_id"],
                "focal_winner_person_id": event["person_id"],
                "focal_winner_name": event["academy_nominee_name"],
                "award_year": int(event["award_year"]),
                "award_category": event["award_category"],
                "control_academy_record_id": c["academy_record_id"],
                "control_nominee_name": c["academy_nominee_name"],
                "control_nominated_film": c["academy_film_title"],
                "control_person_id": pid,
                "control_event_film_id": str(c.get("film_id", "") or ""),
                "control_person_resolved": person_resolved,
                "prior_or_same_year_acting_winner": prior,
                "subsequent_acting_win_through_post_horizon": window_win,
                "control_contaminated": contaminated,
                "pre_acting_film_count": pre_n,
                "post_acting_film_count": post_n,
                "support_eligible": support_ok,
                "primary_control_eligible": bool(person_resolved and support_ok and not contaminated),
            })
    return pd.DataFrame(rows).sort_values(["event_id", "control_nominee_name"], kind="stable").reset_index(drop=True)


def phase5k_design_compliance_v01() -> dict[str, object]:
    return {
        "version": PHASE5K_V01_VERSION,
        "official_source": "Academy Awards Database",
        "award_year_semantics": "eligible_film_year_not_ceremony_year",
        "primary_event": "first_competitive_acting_oscar_win",
        "primary_award_year_min": PRIMARY_AWARD_YEAR_MIN,
        "primary_award_year_max": PRIMARY_AWARD_YEAR_MAX,
        "pre_window": "award_year_minus_4_through_award_year_excluding_event_film",
        "washout": "award_year_plus_1",
        "post_window": "award_year_plus_2_through_award_year_plus_6",
        "minimum_pre_acting_films": MIN_PRE_FILMS,
        "minimum_post_acting_films": MIN_POST_FILMS,
        "rt_critic_score_read": False,
        "rt_audience_score_read": False,
        "rt_score_gap_read": False,
        "reception_comparisons_performed": 0,
        "estimator_model_fits_performed": 0,
        "model_v1_modified": False,
        "model_v2_modified": False,
        "phase5_model_development_reopened": False,
        "causal_oscar_effect_claim_allowed": False,
        "actor_performance_quality_measured": False,
    }
