from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
import re
import unicodedata

import pandas as pd

from .reproducibility import sha256_file

PHASE5K_V01_VERSION = "oscar_acting_event_study_enrichment_design_freeze_v0.1.3"
ACADEMY_SOURCE = "Academy Awards Database"
SOURCE_SHOW_MIN = 1
SOURCE_SHOW_MAX = 95  # through award year 2022 / 95th ceremony
PRIMARY_AWARD_YEAR_MIN = 1974
PRIMARY_AWARD_YEAR_MAX = 2016
PRE_YEARS = 4
WASHOUT_YEARS = 1
POST_START_OFFSET = 2
POST_END_OFFSET = 6
MIN_PRE_FILMS = 3
MIN_POST_FILMS = 3

CANONICAL_ACTING_CATEGORIES = (
    "actor_leading",
    "actor_supporting",
    "actress_leading",
    "actress_supporting",
)
_CATEGORY_MAP = {
    "ACTOR": "actor_leading",
    "ACTOR IN A LEADING ROLE": "actor_leading",
    "ACTOR IN A SUPPORTING ROLE": "actor_supporting",
    "ACTRESS": "actress_leading",
    "ACTRESS IN A LEADING ROLE": "actress_leading",
    "ACTRESS IN A SUPPORTING ROLE": "actress_supporting",
}

FORBIDDEN_OUTCOME_COLUMNS = {
    "critic_score", "audience_score", "score_gap", "gap_direction_class",
    "polarization", "is_polarized", "tomatometer", "audiencescore",
}

RESOLVED_IDENTITY_STATUSES = frozenset({
    "auto_exact_name_title_year",
    "auto_independent_exact_name_title_year",
    "auto_compact_title_year_linked",
    "manual_override",
    "manual_verified_event_film_outside_backbone",
    "manual_verified_person_and_event_film_outside_phase1a",
})

PERSON_LINK_REQUIRED = {
    "film_id", "imdb_id", "person_id", "person_name", "credit_role", "credit_category"
}
META_REQUIRED = {
    "film_id", "imdb_id", "title", "release_year", "imdb_start_year",
    "imdb_primary_title", "imdb_original_title",
}


class _VisibleTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip = 0
        self.tokens: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:  # noqa: ANN001
        if tag.casefold() in {"script", "style", "noscript"}:
            self._skip += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() in {"script", "style", "noscript"} and self._skip:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        for piece in unescape(data).replace("\xa0", " ").splitlines():
            text = re.sub(r"\s+", " ", piece).strip()
            if text:
                self.tokens.append(text)


def canonical_acting_category(label: str) -> str | None:
    return _CATEGORY_MAP.get(re.sub(r"\s+", " ", str(label)).strip().upper())


def _is_ui_token(token: str) -> bool:
    t = token.strip()
    if not t:
        return True
    if t in {"--", "[statuette]"}:
        return False
    low = t.casefold()
    if low in {
        "results", "new search", "modify search", "statistics", "speeches", "print", "share",
        "help", "change view", "copy", "email", "formatted link:", "embed html:", "url:",
        "category (chron)", "category (alpha)", "film (alpha)", "film (chron)",
        "nominee (alpha)", "nominee (chron)", "distributor", "director (credited)",
    }:
        return True
    if t.startswith("[") and t.endswith("]") and t != "[statuette]":
        return True
    if low.startswith("results displayed by") or low.startswith("indicates a win"):
        return True
    if low.startswith("note: names and film titles"):
        return True
    if t.startswith("http://") or t.startswith("https://"):
        return True
    return False


def _clean_tokens(html_text: str) -> list[str]:
    parser = _VisibleTextExtractor()
    parser.feed(html_text)
    return [t for t in parser.tokens if not _is_ui_token(t)]


_YEAR_RE = re.compile(r"^(?P<year>\d{4})(?:/\d{2,4})?\s+\((?P<show>\d+)(?:st|nd|rd|th)\)$", re.I)
_CHAR_RE = re.compile(r'^\{["“](.*?)["”]\}$')


def parse_academy_results_html(html_text: str, *, page_kind: str) -> pd.DataFrame:
    """Parse Academy results into acting records without inferring winner styling.

    Winner status is supplied by merging an all-nominee page with a winners-only page.
    """
    if page_kind not in {"all", "winners"}:
        raise ValueError("page_kind must be 'all' or 'winners'")
    tokens = _clean_tokens(html_text)
    rows: list[dict] = []
    current_year: int | None = None
    current_show: int | None = None
    current_category: str | None = None
    i = 0
    while i < len(tokens):
        token = tokens[i]
        ym = _YEAR_RE.match(token)
        if ym:
            current_year = int(ym.group("year"))
            current_show = int(ym.group("show"))
            current_category = None
            i += 1
            continue
        cat = canonical_acting_category(token)
        if cat:
            current_category = cat
            i += 1
            continue
        # Non-acting categories explicitly reset category context.
        if token.isupper() and len(token) <= 80 and token not in {"--"}:
            if canonical_acting_category(token) is None:
                current_category = None
                i += 1
                continue
        if current_year is not None and current_category is not None:
            # Academy display sequence: nominee, --, film, {"character"}
            if i + 2 < len(tokens) and tokens[i + 1] == "--":
                nominee = token
                film = tokens[i + 2]
                if canonical_acting_category(nominee) or _YEAR_RE.match(nominee):
                    i += 1
                    continue
                character = ""
                jump = 3
                if i + 3 < len(tokens):
                    cm = _CHAR_RE.match(tokens[i + 3])
                    if cm:
                        character = cm.group(1).strip()
                        jump = 4
                key_text = f"{current_year}|{current_category}|{normalize_text(nominee)}|{normalize_text(film)}"
                rows.append({
                    "academy_record_id": "P5K_" + sha256(key_text.encode("utf-8")).hexdigest()[:16],
                    "academy_award_year": current_year,
                    "academy_show_number": current_show,
                    "award_category": current_category,
                    "academy_nominee_name": nominee,
                    "academy_film_title": film,
                    "character_name": character,
                    "page_kind": page_kind,
                })
                i += jump
                # Any note/statuette tokens will be skipped naturally.
                continue
        i += 1
    out = pd.DataFrame(rows)
    cols = [
        "academy_record_id", "academy_award_year", "academy_show_number", "award_category",
        "academy_nominee_name", "academy_film_title", "character_name", "page_kind",
    ]
    if out.empty:
        return pd.DataFrame(columns=cols)
    out = out.drop_duplicates(cols[:-1]).sort_values(
        ["academy_award_year", "award_category", "academy_nominee_name", "academy_film_title"],
        kind="stable",
    ).reset_index(drop=True)
    return out[cols]


def merge_nominees_and_winners(all_records: pd.DataFrame, winner_records: pd.DataFrame) -> pd.DataFrame:
    key = ["academy_award_year", "award_category", "academy_nominee_name", "academy_film_title"]
    if all_records.empty:
        raise ValueError("Academy all-nominee records are empty")
    a = all_records.copy()
    w = winner_records.copy()
    for frame in (a, w):
        if not frame.empty:
            frame["_key"] = frame[key].astype(str).agg("|".join, axis=1)
    winner_keys = set(w.get("_key", pd.Series(dtype=str)))
    all_keys = set(a["_key"])
    extra = winner_keys - all_keys
    if extra:
        raise ValueError(f"Academy winners-only records not found in all-nominee registry: {len(extra)}")
    a["winner_flag"] = a["_key"].isin(winner_keys).map(bool)
    a = a.drop(columns="_key")
    return a.sort_values(
        ["academy_award_year", "award_category", "academy_nominee_name", "academy_film_title"],
        kind="stable",
    ).reset_index(drop=True)


def normalize_text(value: str) -> str:
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("&", " and ")
    text = re.sub(r"[^0-9A-Za-z]+", " ", text).casefold()
    return re.sub(r"\s+", " ", text).strip()


def _compact_title(value: str) -> str:
    """Compact normalized title for conservative punctuation/spacing recovery."""
    return re.sub(r"[^0-9a-z]+", "", normalize_text(value))


def assert_outcome_blind_v01(*frames: pd.DataFrame) -> None:
    for frame in frames:
        bad = {c for c in frame.columns if normalize_text(c).replace(" ", "_") in FORBIDDEN_OUTCOME_COLUMNS}
        if bad:
            raise ValueError(f"Phase 5K v0.1 forbids reception outcome columns: {sorted(bad)}")


def verify_source_page_manifest_v01(manifest: pd.DataFrame, raw_root: str | Path) -> None:
    required = {"academy_show_number", "page_kind", "relative_path", "sha256", "source_url"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Phase 5K source manifest missing columns: {sorted(missing)}")
    if manifest.duplicated(["academy_show_number", "page_kind"]).any():
        raise ValueError("Phase 5K source manifest has duplicate show/page_kind rows")
    root = Path(raw_root)
    for row in manifest.itertuples(index=False):
        path = root / str(row.relative_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        if sha256_file(path) != str(row.sha256):
            raise ValueError(f"Phase 5K Academy source hash mismatch: {path}")
    pairs = manifest.groupby("academy_show_number")["page_kind"].agg(lambda x: set(map(str, x)))
    if not all(v == {"all", "winners"} for v in pairs):
        raise ValueError("Each Academy show must have both all and winners source pages")


def academy_registry_from_source_manifest_v01(manifest: pd.DataFrame, raw_root: str | Path) -> pd.DataFrame:
    verify_source_page_manifest_v01(manifest, raw_root)
    root = Path(raw_root)
    records = []
    for show, g in manifest.groupby("academy_show_number", sort=True):
        paths = {str(r.page_kind): root / str(r.relative_path) for r in g.itertuples(index=False)}
        all_rec = parse_academy_results_html(paths["all"].read_text(encoding="utf-8"), page_kind="all")
        win_rec = parse_academy_results_html(paths["winners"].read_text(encoding="utf-8"), page_kind="winners")
        merged = merge_nominees_and_winners(all_rec, win_rec)
        merged["source_show_number_requested"] = int(show)
        merged["all_page_sha256"] = str(g.loc[g["page_kind"].eq("all"), "sha256"].iloc[0])
        merged["winners_page_sha256"] = str(g.loc[g["page_kind"].eq("winners"), "sha256"].iloc[0])
        records.append(merged)
    if not records:
        raise ValueError("Phase 5K source manifest produced no Academy acting records")
    out = pd.concat(records, ignore_index=True)
    if out.duplicated(["academy_record_id"]).any():
        # Identical nomination should not occur across show pages.
        raise ValueError("Phase 5K Academy registry has duplicate academy_record_id")
    return out.sort_values(
        ["academy_award_year", "award_category", "academy_nominee_name"], kind="stable"
    ).reset_index(drop=True)


def _require_columns(df: pd.DataFrame, required: set[str], label: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Phase 5K {label} missing columns: {sorted(missing)}")


def _acting_links(person_links: pd.DataFrame) -> pd.DataFrame:
    _require_columns(person_links, PERSON_LINK_REQUIRED, "person links")
    out = person_links.copy()
    out["credit_role"] = out["credit_role"].astype(str)
    out["credit_category"] = out["credit_category"].astype(str).str.casefold()
    out = out[
        out["credit_role"].eq("principal_cast")
        & out["credit_category"].isin(["actor", "actress"])
    ].copy()
    out["film_id"] = out["film_id"].astype(str)
    out["person_id"] = out["person_id"].astype(str)
    out["person_name_norm"] = out["person_name"].map(normalize_text)
    return out


def _metadata_for_crosswalk(metadata: pd.DataFrame) -> pd.DataFrame:
    _require_columns(metadata, META_REQUIRED, "metadata")
    m = metadata.copy()
    if m["film_id"].astype(str).duplicated().any():
        raise ValueError("Phase 5K metadata film_id must be unique")
    m["film_id"] = m["film_id"].astype(str)
    m["release_year"] = pd.to_numeric(m["release_year"], errors="coerce")
    m["imdb_start_year"] = pd.to_numeric(m["imdb_start_year"], errors="coerce")
    return m


def build_identity_crosswalk_v01(
    academy_registry: pd.DataFrame,
    person_links: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    analysis_year_min: int = 1970,
    analysis_year_max: int = 2022,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the outcome-blind Academy→IMDb/film crosswalk.

    Resolution hierarchy:
    1. Preserve v0.1 exact name+title+year matches on a frozen principal acting pair.
    2. If no linked pair is found, allow a unique exact normalized person identity and
       a unique exact normalized film identity/year to resolve independently. The
       Academy nomination itself supplies the person↔film relationship, so requiring
       IMDb principals to duplicate that relationship would systematically under-match
       supporting performers.
    3. Allow conservative compact-title recovery (punctuation/spacing only) only when
       the resulting person-film pair exists in the frozen principal acting links.
    """
    assert_outcome_blind_v01(academy_registry, person_links, metadata)
    links = _acting_links(person_links)
    meta = _metadata_for_crosswalk(metadata)

    lm = links.merge(
        meta[["film_id", "imdb_id", "title", "release_year", "imdb_start_year", "imdb_primary_title", "imdb_original_title"]],
        on=["film_id", "imdb_id"], how="inner", validate="many_to_one",
    )
    title_cols = ["title", "imdb_primary_title", "imdb_original_title"]
    for c in title_cols:
        lm[c + "_norm"] = lm[c].fillna("").map(normalize_text)
        lm[c + "_compact"] = lm[c].fillna("").map(_compact_title)
        meta[c + "_norm"] = meta[c].fillna("").map(normalize_text)
        meta[c + "_compact"] = meta[c].fillna("").map(_compact_title)

    people = links[["person_id", "person_name", "person_name_norm"]].drop_duplicates()
    valid_pairs = set(
        map(tuple, links[["person_id", "film_id"]].drop_duplicates().to_records(index=False))
    )

    target = academy_registry[
        academy_registry["academy_award_year"].between(analysis_year_min, analysis_year_max)
    ].copy()
    rows = []
    manual_rows = []

    for rec in target.itertuples(index=False):
        award_year = int(rec.academy_award_year)
        name_norm = normalize_text(rec.academy_nominee_name)
        title_norm = normalize_text(rec.academy_film_title)
        title_compact = _compact_title(rec.academy_film_title)

        # v0.1 rule: exact name/title/year among frozen principal acting pairs.
        linked = lm[lm["person_name_norm"].eq(name_norm)].copy()
        if not linked.empty:
            title_match = pd.Series(False, index=linked.index)
            for col in title_cols:
                title_match |= linked[col + "_norm"].eq(title_norm)
            year_match = (
                linked["release_year"].sub(award_year).abs().le(1)
                | linked["imdb_start_year"].sub(award_year).abs().le(1)
            )
            linked = linked[title_match & year_match].copy()
        linked_pairs = (
            linked[["person_id", "film_id", "imdb_id"]].drop_duplicates()
            if not linked.empty else pd.DataFrame(columns=["person_id", "film_id", "imdb_id"])
        )

        person_candidates = people[people["person_name_norm"].eq(name_norm)][
            ["person_id", "person_name"]
        ].drop_duplicates("person_id")

        exact_mask = pd.Series(False, index=meta.index)
        for col in title_cols:
            exact_mask |= meta[col + "_norm"].eq(title_norm)
        exact_films = meta[exact_mask].copy()
        if not exact_films.empty:
            exact_year_match = (
                exact_films["release_year"].sub(award_year).abs().le(1)
                | exact_films["imdb_start_year"].sub(award_year).abs().le(1)
            )
            exact_films = exact_films[exact_year_match].drop_duplicates("film_id")

        compact_mask = pd.Series(False, index=meta.index)
        for col in title_cols:
            compact_mask |= meta[col + "_compact"].eq(title_compact)
        compact_films = meta[compact_mask].copy()
        if not compact_films.empty:
            compact_year_match = (
                compact_films["release_year"].sub(award_year).abs().le(1)
                | compact_films["imdb_start_year"].sub(award_year).abs().le(1)
            )
            compact_films = compact_films[compact_year_match].drop_duplicates("film_id")

        status = "unresolved"
        person_id = film_id = imdb_id = ""
        candidate_count = 0

        if len(linked_pairs) == 1:
            p = linked_pairs.iloc[0]
            status = "auto_exact_name_title_year"
            person_id = str(p["person_id"])
            film_id = str(p["film_id"])
            imdb_id = str(p["imdb_id"])
            candidate_count = 1
        elif len(linked_pairs) > 1:
            status = "ambiguous"
            candidate_count = int(len(linked_pairs))
        elif len(person_candidates) == 1 and len(exact_films) == 1:
            p = person_candidates.iloc[0]
            f = exact_films.iloc[0]
            status = "auto_independent_exact_name_title_year"
            person_id = str(p["person_id"])
            film_id = str(f["film_id"])
            imdb_id = str(f["imdb_id"])
            candidate_count = 1
        elif len(person_candidates) == 1 and len(compact_films) == 1:
            p = person_candidates.iloc[0]
            f = compact_films.iloc[0]
            pair = (str(p["person_id"]), str(f["film_id"]))
            if pair in valid_pairs:
                status = "auto_compact_title_year_linked"
                person_id = pair[0]
                film_id = pair[1]
                imdb_id = str(f["imdb_id"])
                candidate_count = 1
        elif len(person_candidates) > 1 or len(exact_films) > 1 or len(compact_films) > 1:
            status = "ambiguous"
            candidate_count = max(
                int(len(person_candidates)),
                int(len(exact_films)),
                int(len(compact_films)),
            )

        row = {k: getattr(rec, k) for k in academy_registry.columns if hasattr(rec, k)}
        row.update({
            "academy_nominee_name_norm": name_norm,
            "academy_film_title_norm": title_norm,
            "identity_resolution_status": status,
            "imdb_person_id": person_id,
            "film_id": film_id,
            "imdb_event_film_id": imdb_id,
            "candidate_pair_count": int(candidate_count),
        })
        rows.append(row)

        if status not in RESOLVED_IDENTITY_STATUSES:
            manual_rows.append({
                "academy_record_id": rec.academy_record_id,
                "academy_award_year": award_year,
                "award_category": rec.award_category,
                "academy_nominee_name": rec.academy_nominee_name,
                "academy_film_title": rec.academy_film_title,
                "winner_flag": bool(rec.winner_flag),
                "identity_resolution_status": status,
                "candidate_pair_count": int(candidate_count),
                "candidate_imdb_person_ids": ";".join(sorted(set(person_candidates["person_id"].astype(str)))) if not person_candidates.empty else "",
                "candidate_film_ids": ";".join(sorted(set(exact_films.get("film_id", pd.Series(dtype=str)).astype(str)))) if not exact_films.empty else "",
                "review_action": "manual_identity_and_event_film_adjudication",
            })

    crosswalk = pd.DataFrame(rows)
    manual = pd.DataFrame(manual_rows)
    return crosswalk, manual

def apply_identity_overrides_v01(
    crosswalk: pd.DataFrame,
    overrides: pd.DataFrame | None,
    person_links: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Apply auditable manual identity overrides using frozen person and film universes.

    v0.1.1 intentionally validates person and film independently. The Academy record is
    the source establishing that the nominee performed in the nominated film; a missing
    IMDb principal-cast row must not invalidate an otherwise verified Academy identity.
    """
    if overrides is None or overrides.empty:
        return crosswalk.copy()
    required = {"academy_record_id", "imdb_person_id", "film_id", "override_note"}
    _require_columns(overrides, required, "identity overrides")
    if overrides["academy_record_id"].astype(str).duplicated().any():
        raise ValueError("Phase 5K identity overrides must be unique by academy_record_id")

    links = _acting_links(person_links)
    meta = _metadata_for_crosswalk(metadata)
    valid_films = set(meta["film_id"].astype(str))
    valid_people = set(links["person_id"].astype(str))
    out = crosswalk.copy()
    valid_record_ids = set(out["academy_record_id"].astype(str))

    for ov in overrides.itertuples(index=False):
        rid = str(ov.academy_record_id)
        person = str(ov.imdb_person_id)
        film = str(ov.film_id)
        if rid not in valid_record_ids:
            raise ValueError(f"Phase 5K override academy_record_id not found: {rid}")
        if person not in valid_people:
            raise ValueError(f"Phase 5K override person_id not found in frozen acting-person universe: {rid}")
        if film not in valid_films:
            raise ValueError(f"Phase 5K override film_id not found in frozen metadata backbone: {rid}")
        mask = out["academy_record_id"].astype(str).eq(rid)
        imdb_id = str(meta.loc[meta["film_id"].eq(film), "imdb_id"].iloc[0])
        out.loc[mask, "imdb_person_id"] = person
        out.loc[mask, "film_id"] = film
        out.loc[mask, "imdb_event_film_id"] = imdb_id
        out.loc[mask, "identity_resolution_status"] = "manual_override"
        out.loc[mask, "candidate_pair_count"] = 1
        out.loc[mask, "override_note"] = str(ov.override_note)
    return out


def apply_event_film_outside_backbone_exceptions_v01(
    crosswalk: pd.DataFrame,
    exceptions: pd.DataFrame | None,
    person_links: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Resolve verified Academy identities whose nominated film is outside Phase 1A.

    This is an outcome-blind manual exception path. It may only be used when:
    - the Academy record already exists in the Phase 5K crosswalk;
    - the selected IMDb person exists in the frozen Phase 1A acting-person universe; and
    - the externally verified IMDb event-film ID is *absent* from the frozen Phase 1A
      metadata backbone.

    The internal film_id intentionally remains blank. The event film is therefore absent
    from every pre/post support count by construction, while the resolved person identity
    remains usable for actor-film support windows.
    """
    if exceptions is None or exceptions.empty:
        return crosswalk.copy()

    required = {
        "academy_record_id", "imdb_person_id", "imdb_event_film_id",
        "evidence_url", "exception_note",
    }
    _require_columns(exceptions, required, "event-film-outside-backbone exceptions")
    if exceptions["academy_record_id"].astype(str).duplicated().any():
        raise ValueError(
            "Phase 5K event-film exceptions must be unique by academy_record_id"
        )

    links = _acting_links(person_links)
    meta = _metadata_for_crosswalk(metadata)
    valid_people = set(links["person_id"].astype(str))
    frozen_imdb_films = set(meta["imdb_id"].astype(str))

    out = crosswalk.copy()
    valid_record_ids = set(out["academy_record_id"].astype(str))

    for ex in exceptions.itertuples(index=False):
        rid = str(ex.academy_record_id).strip()
        person = str(ex.imdb_person_id).strip()
        event_imdb = str(ex.imdb_event_film_id).strip()
        evidence_url = str(ex.evidence_url).strip()
        note = str(ex.exception_note).strip()

        if rid not in valid_record_ids:
            raise ValueError(f"Phase 5K event-film exception record not found: {rid}")
        person_outside_phase1a = False
        if hasattr(ex, "person_outside_phase1a"):
            raw_flag = getattr(ex, "person_outside_phase1a")
            person_outside_phase1a = str(raw_flag).strip().casefold() in {"true", "1", "yes", "y"}

        person_in_phase1a = person in valid_people
        if not person_in_phase1a:
            if not person_outside_phase1a:
                raise ValueError(
                    f"Phase 5K event-film exception person not found in frozen acting-person universe "
                    f"without explicit person_outside_phase1a flag: {rid}"
                )
            if not re.fullmatch(r"nm\d+", person):
                raise ValueError(
                    f"Phase 5K outside-Phase1A person exception requires a canonical IMDb nm ID: {rid}"
                )
        elif person_outside_phase1a:
            raise ValueError(
                f"Phase 5K person_outside_phase1a flag is TRUE but person exists in frozen acting-person universe: {rid}"
            )
        if not re.fullmatch(r"tt\d+", event_imdb):
            raise ValueError(
                f"Phase 5K event-film exception requires a canonical IMDb tt ID: {rid}"
            )
        if event_imdb in frozen_imdb_films:
            raise ValueError(
                f"Phase 5K event-film exception IMDb title already exists in frozen metadata; "
                f"use a normal film_id override instead: {rid}"
            )
        if not evidence_url:
            raise ValueError(f"Phase 5K event-film exception requires evidence_url: {rid}")
        if not note:
            raise ValueError(f"Phase 5K event-film exception requires exception_note: {rid}")

        mask = out["academy_record_id"].astype(str).eq(rid)
        current = str(out.loc[mask, "identity_resolution_status"].iloc[0])
        if current in RESOLVED_IDENTITY_STATUSES:
            raise ValueError(
                f"Phase 5K event-film exception would overwrite an already resolved record: {rid}"
            )

        out.loc[mask, "imdb_person_id"] = person
        out.loc[mask, "film_id"] = ""
        out.loc[mask, "imdb_event_film_id"] = event_imdb
        out.loc[mask, "identity_resolution_status"] = (
            "manual_verified_event_film_outside_backbone"
            if person_in_phase1a
            else "manual_verified_person_and_event_film_outside_phase1a"
        )
        out.loc[mask, "candidate_pair_count"] = 1
        out.loc[mask, "exception_evidence_url"] = evidence_url
        out.loc[mask, "exception_note"] = note

    return out


def build_first_win_event_registry_v01(
    academy_registry: pd.DataFrame,
    resolved_crosswalk: pd.DataFrame,
) -> pd.DataFrame:
    all_wins = academy_registry[academy_registry["winner_flag"].astype(bool)].copy()
    all_wins["nominee_norm"] = all_wins["academy_nominee_name"].map(normalize_text)
    first_year = all_wins.groupby("nominee_norm")["academy_award_year"].min()

    x = resolved_crosswalk.copy()
    x["nominee_norm"] = x["academy_nominee_name"].map(normalize_text)
    x["first_competitive_acting_win_year"] = x["nominee_norm"].map(first_year)
    focal = x[
        x["winner_flag"].astype(bool)
        & x["academy_award_year"].between(PRIMARY_AWARD_YEAR_MIN, PRIMARY_AWARD_YEAR_MAX)
        & x["academy_award_year"].eq(x["first_competitive_acting_win_year"])
    ].copy()
    focal["identity_resolved"] = focal["identity_resolution_status"].isin(RESOLVED_IDENTITY_STATUSES)
    focal["event_id"] = focal.apply(
        lambda r: "P5K_EVT_" + sha256(
            f"{r['academy_award_year']}|{r['award_category']}|{r['nominee_norm']}".encode("utf-8")
        ).hexdigest()[:12], axis=1,
    )
    if focal["event_id"].duplicated().any():
        raise ValueError("Phase 5K multiple first-win event records map to one event identity")
    focal["pre_start_year"] = focal["academy_award_year"] - PRE_YEARS
    focal["pre_end_year"] = focal["academy_award_year"]
    focal["washout_year"] = focal["academy_award_year"] + WASHOUT_YEARS
    focal["post_start_year"] = focal["academy_award_year"] + POST_START_OFFSET
    focal["post_end_year"] = focal["academy_award_year"] + POST_END_OFFSET
    focal["full_horizon_year_eligible"] = True
    return focal.sort_values(["academy_award_year", "award_category", "academy_nominee_name"], kind="stable").reset_index(drop=True)


def _acting_film_years(person_links: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    links = _acting_links(person_links)
    meta = _metadata_for_crosswalk(metadata)
    out = links[["person_id", "film_id"]].drop_duplicates().merge(
        meta[["film_id", "release_year"]], on="film_id", how="inner", validate="many_to_one"
    )
    out["release_year"] = pd.to_numeric(out["release_year"], errors="coerce")
    return out.dropna(subset=["release_year"])


def add_event_support_counts_v01(events: pd.DataFrame, person_links: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    acting = _acting_film_years(person_links, metadata)
    out = events.copy()
    support_rows = []
    for r in out.itertuples(index=False):
        if not bool(r.identity_resolved) or not str(r.imdb_person_id):
            support_rows.append((0, 0, False))
            continue
        g = acting[acting["person_id"].eq(str(r.imdb_person_id))].copy()
        if str(r.film_id):
            g = g[~g["film_id"].eq(str(r.film_id))]
        pre = g[g["release_year"].between(int(r.pre_start_year), int(r.pre_end_year))]["film_id"].nunique()
        post = g[g["release_year"].between(int(r.post_start_year), int(r.post_end_year))]["film_id"].nunique()
        support_rows.append((int(pre), int(post), bool(pre >= MIN_PRE_FILMS and post >= MIN_POST_FILMS)))
    out[["pre_acting_film_count", "post_acting_film_count", "primary_support_eligible"]] = pd.DataFrame(
        support_rows, index=out.index
    )
    out["primary_support_eligible"] = out["primary_support_eligible"].astype(bool)
    return out


def build_control_registry_v01(
    events: pd.DataFrame,
    academy_registry: pd.DataFrame,
    resolved_crosswalk: pd.DataFrame,
    person_links: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    cross = resolved_crosswalk.copy()
    cross["nominee_norm"] = cross["academy_nominee_name"].map(normalize_text)
    wins = academy_registry[academy_registry["winner_flag"].astype(bool)].copy()
    wins["nominee_norm"] = wins["academy_nominee_name"].map(normalize_text)
    win_years = wins.groupby("nominee_norm")["academy_award_year"].apply(lambda s: sorted(set(map(int, s))))
    acting = _acting_film_years(person_links, metadata)
    rows = []
    for ev in events.itertuples(index=False):
        candidates = cross[
            cross["academy_award_year"].eq(int(ev.academy_award_year))
            & cross["award_category"].eq(ev.award_category)
            & ~cross["winner_flag"].astype(bool)
        ].copy()
        for c in candidates.itertuples(index=False):
            years = win_years.get(c.nominee_norm, [])
            prior = any(y < int(ev.academy_award_year) for y in years)
            subsequent = any(int(ev.academy_award_year) < y <= int(ev.post_end_year) for y in years)
            resolved = c.identity_resolution_status in RESOLVED_IDENTITY_STATUSES
            pre = post = 0
            if resolved and str(c.imdb_person_id):
                g = acting[acting["person_id"].eq(str(c.imdb_person_id))].copy()
                if str(c.film_id):
                    g = g[~g["film_id"].eq(str(c.film_id))]
                pre = int(g[g["release_year"].between(int(ev.pre_start_year), int(ev.pre_end_year))]["film_id"].nunique())
                post = int(g[g["release_year"].between(int(ev.post_start_year), int(ev.post_end_year))]["film_id"].nunique())
            support = bool(pre >= MIN_PRE_FILMS and post >= MIN_POST_FILMS)
            rows.append({
                "event_id": ev.event_id,
                "winner_name": ev.academy_nominee_name,
                "academy_award_year": int(ev.academy_award_year),
                "award_category": ev.award_category,
                "control_academy_record_id": c.academy_record_id,
                "control_nominee_name": c.academy_nominee_name,
                "control_nominated_film": c.academy_film_title,
                "control_identity_resolution_status": c.identity_resolution_status,
                "control_imdb_person_id": c.imdb_person_id,
                "control_film_id": c.film_id,
                "prior_competitive_acting_win": bool(prior),
                "subsequent_win_through_focal_post_horizon": bool(subsequent),
                "pre_acting_film_count": pre,
                "post_acting_film_count": post,
                "support_eligible": support,
                "control_eligible": bool(resolved and support and not prior and not subsequent),
            })
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class Phase5KFreezeSummary:
    academy_acting_records: int
    crosswalk_records: int
    unresolved_crosswalk_records: int
    first_win_events: int
    resolved_first_win_events: int
    primary_support_events: int
    candidate_controls: int
    eligible_controls: int


def summarize_phase5k_v01(
    academy_registry: pd.DataFrame,
    crosswalk: pd.DataFrame,
    events: pd.DataFrame,
    controls: pd.DataFrame,
) -> Phase5KFreezeSummary:
    resolved = crosswalk["identity_resolution_status"].isin(RESOLVED_IDENTITY_STATUSES)
    return Phase5KFreezeSummary(
        academy_acting_records=int(len(academy_registry)),
        crosswalk_records=int(len(crosswalk)),
        unresolved_crosswalk_records=int((~resolved).sum()),
        first_win_events=int(len(events)),
        resolved_first_win_events=int(events.get("identity_resolved", pd.Series(dtype=bool)).sum()),
        primary_support_events=int(events.get("primary_support_eligible", pd.Series(dtype=bool)).sum()),
        candidate_controls=int(len(controls)),
        eligible_controls=int(controls.get("control_eligible", pd.Series(dtype=bool)).sum()),
    )
