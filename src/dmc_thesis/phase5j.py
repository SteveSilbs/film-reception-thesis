from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

PHASE5J_V01_VERSION = "tier5_actor_to_director_role_transition_case_studies_v0.1"
EXPECTED_FILM_ROWS = 13_180
MIN_PURE_ROLE_FILMS = 3
MIN_TRANSITION_PERIOD_FILMS = 3

CASE_REGISTRY = (
    ("Regina King", "nm0005093"),
    ("Ben Affleck", "nm0000255"),
    ("Clint Eastwood", "nm0000142"),
    ("Jordan Peele", "nm1443502"),
    ("Ron Howard", "nm0000165"),
    ("Sylvester Stallone", "nm0000230"),
    ("Bradley Cooper", "nm0177896"),
    ("Greta Gerwig", "nm1950086"),
    ("John Krasinski", "nm1024677"),
    ("Elizabeth Banks", "nm0006969"),
    ("Angelina Jolie", "nm0001401"),
    ("Penny Marshall", "nm0001508"),
    ("Jodie Foster", "nm0000149"),
    ("Ben Stiller", "nm0001774"),
)
CASE_ORDER = {name: i + 1 for i, (name, _) in enumerate(CASE_REGISTRY)}
ID_TO_CASE = {pid: name for name, pid in CASE_REGISTRY}
CASE_TO_ID = {name: pid for name, pid in CASE_REGISTRY}

BRIDGE_REQUIRED = {"film_id", "entity_type", "entity_id", "entity_name"}
META_REQUIRED = {"film_id", "title", "release_year"}
OUTCOME_REQUIRED = {"film_id", "critic_score", "audience_score", "score_gap"}
ROLE_ORDER = {"actor_only": 0, "director_only": 1, "actor_and_director": 2}
TRANSITION_ORDER = {"before": 0, "transition_year": 1, "after": 2}


@dataclass(frozen=True)
class Phase5JAudit:
    case_studies: int
    resolved_identities: int
    person_film_rows: int
    pure_role_supported_cases: int
    actor_only_prepost_supported_cases: int


def frozen_identity_registry_v01() -> pd.DataFrame:
    return pd.DataFrame([
        {"case_order": CASE_ORDER[name], "case_study": name, "entity_id": pid}
        for name, pid in CASE_REGISTRY
    ])


def _require_columns(df: pd.DataFrame, required: set[str], label: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Phase 5J {label} missing columns: {sorted(missing)}")


def _validate_film_universe(metadata: pd.DataFrame, outcomes: pd.DataFrame, expected_film_rows: int) -> pd.DataFrame:
    _require_columns(metadata, META_REQUIRED, "metadata")
    _require_columns(outcomes, OUTCOME_REQUIRED, "outcomes")
    for label, df in (("metadata", metadata), ("outcomes", outcomes)):
        if len(df) != expected_film_rows:
            raise ValueError(f"Phase 5J {label} requires exactly {expected_film_rows:,} frozen film rows")
        if df["film_id"].isna().any() or df["film_id"].astype(str).duplicated().any():
            raise ValueError(f"Phase 5J {label} requires unique non-null film_id values")

    m = metadata[list(META_REQUIRED)].copy()
    o = outcomes[list(OUTCOME_REQUIRED)].copy()
    m["film_id"] = m["film_id"].astype(str)
    o["film_id"] = o["film_id"].astype(str)
    if set(m["film_id"]) != set(o["film_id"]):
        raise ValueError("Phase 5J metadata/outcome film universes differ")
    f = m.merge(o, on="film_id", validate="one_to_one")
    for c in ("release_year", "critic_score", "audience_score", "score_gap"):
        f[c] = pd.to_numeric(f[c], errors="coerce")
    if f[["release_year", "critic_score", "audience_score", "score_gap"]].isna().any().any():
        raise ValueError("Phase 5J requires complete release year and reception outcomes")
    if not np.allclose(f["audience_score"] - f["critic_score"], f["score_gap"], atol=1e-9):
        raise ValueError("Phase 5J score_gap is inconsistent with audience minus critic score")
    return f


def build_person_role_trajectory_v01(
    bridge: pd.DataFrame,
    metadata: pd.DataFrame,
    outcomes: pd.DataFrame,
    *,
    expected_film_rows: int = EXPECTED_FILM_ROWS,
) -> tuple[pd.DataFrame, pd.DataFrame, Phase5JAudit]:
    _require_columns(bridge, BRIDGE_REQUIRED, "bridge")
    films = _validate_film_universe(metadata, outcomes, expected_film_rows)

    b = bridge.copy()
    b["film_id"] = b["film_id"].astype(str)
    b["entity_id"] = b["entity_id"].astype(str)
    b["entity_type"] = b["entity_type"].astype(str)
    b = b[b["entity_type"].isin(["actor", "director"]) & b["entity_id"].isin(ID_TO_CASE)].copy()

    present = set(b["entity_id"])
    missing = sorted(set(ID_TO_CASE) - present)
    if missing:
        raise ValueError(f"Phase 5J frozen identities unresolved in bridge: {missing}")

    identity = frozen_identity_registry_v01()
    counts = b.groupby(["entity_id", "entity_type"])["film_id"].nunique().unstack(fill_value=0)
    for role in ("actor", "director"):
        identity[f"{role}_linked_unique_films"] = identity["entity_id"].map(counts.get(role, pd.Series(dtype=int))).fillna(0).astype(int)
    names = b.drop_duplicates("entity_id").set_index("entity_id")["entity_name"]
    identity["stored_entity_name"] = identity["entity_id"].map(names).fillna("")
    identity["identity_resolved"] = identity["entity_id"].isin(present)

    rows = []
    for case, pid in CASE_REGISTRY:
        pb = b[b["entity_id"].eq(pid)]
        actor = set(pb.loc[pb["entity_type"].eq("actor"), "film_id"])
        director = set(pb.loc[pb["entity_type"].eq("director"), "film_id"])
        union = actor | director
        if not actor or not director:
            # Still a valid frozen identity only when both roles exist in the frozen bridge.
            # Phase 5J is specifically a role-transition study, so missing a role is fatal.
            raise ValueError(f"Phase 5J {case} lacks frozen actor or director role links")
        for fid in sorted(union):
            is_actor = fid in actor
            is_director = fid in director
            if is_actor and is_director:
                group = "actor_and_director"
            elif is_actor:
                group = "actor_only"
            elif is_director:
                group = "director_only"
            else:
                raise AssertionError("unreachable")
            rows.append({
                "case_order": CASE_ORDER[case],
                "case_study": case,
                "entity_id": pid,
                "film_id": fid,
                "is_actor": bool(is_actor),
                "is_director": bool(is_director),
                "role_group": group,
            })
    membership = pd.DataFrame(rows)
    if membership.duplicated(["case_study", "film_id"]).any():
        raise ValueError("Phase 5J person-film role membership is not mutually exclusive")

    traj = membership.merge(films, on="film_id", how="left", validate="many_to_one")
    if traj["release_year"].isna().any():
        raise ValueError("Phase 5J role bridge includes film IDs absent from frozen film universe")
    traj["absolute_gap"] = traj["score_gap"].abs()
    traj["gap_direction"] = np.select(
        [traj["score_gap"] > 0, traj["score_gap"] < 0],
        ["audience_higher", "critic_higher"],
        default="aligned",
    )

    first_dir = traj[traj["is_director"]].groupby("case_study")["release_year"].min().astype(int)
    traj["first_directing_year"] = traj["case_study"].map(first_dir).astype(int)
    traj["years_from_directing_onset"] = traj["release_year"] - traj["first_directing_year"]
    traj["transition_period"] = "directing_involved"
    actor_only = traj["role_group"].eq("actor_only")
    traj.loc[actor_only & (traj["release_year"] < traj["first_directing_year"]), "transition_period"] = "before"
    traj.loc[actor_only & (traj["release_year"] == traj["first_directing_year"]), "transition_period"] = "transition_year"
    traj.loc[actor_only & (traj["release_year"] > traj["first_directing_year"]), "transition_period"] = "after"

    traj = traj.sort_values(["case_order", "release_year", "film_id"], kind="stable").reset_index(drop=True)
    traj["career_film_index"] = traj.groupby("case_study").cumcount() + 1

    role_counts = traj.groupby(["case_study", "role_group"]).size().unstack(fill_value=0)
    supported = (
        role_counts.get("actor_only", pd.Series(0, index=role_counts.index)).ge(MIN_PURE_ROLE_FILMS)
        & role_counts.get("director_only", pd.Series(0, index=role_counts.index)).ge(MIN_PURE_ROLE_FILMS)
    )
    traj["pure_role_comparison_supported"] = traj["case_study"].map(supported).fillna(False).astype(bool)

    aop = traj[traj["role_group"].eq("actor_only") & traj["transition_period"].isin(["before", "after"])]
    prepost_counts = aop.groupby(["case_study", "transition_period"]).size().unstack(fill_value=0)
    prepost_supported = (
        prepost_counts.get("before", pd.Series(0, index=prepost_counts.index)).ge(MIN_TRANSITION_PERIOD_FILMS)
        & prepost_counts.get("after", pd.Series(0, index=prepost_counts.index)).ge(MIN_TRANSITION_PERIOD_FILMS)
    )
    traj["actor_only_prepost_supported"] = traj["case_study"].map(prepost_supported).fillna(False).astype(bool)

    audit = Phase5JAudit(
        case_studies=len(CASE_REGISTRY),
        resolved_identities=int(identity["identity_resolved"].sum()),
        person_film_rows=len(traj),
        pure_role_supported_cases=int(supported.sum()),
        actor_only_prepost_supported_cases=int(prepost_supported.sum()),
    )
    return traj, identity, audit


def _group_summary(g: pd.DataFrame) -> dict[str, float | int]:
    return {
        "film_count": int(len(g)),
        "critic_mean": float(g["critic_score"].mean()),
        "critic_median": float(g["critic_score"].median()),
        "audience_mean": float(g["audience_score"].mean()),
        "audience_median": float(g["audience_score"].median()),
        "gap_mean": float(g["score_gap"].mean()),
        "gap_median": float(g["score_gap"].median()),
        "absolute_gap_mean": float(g["absolute_gap"].mean()),
        "absolute_gap_median": float(g["absolute_gap"].median()),
        "critic_score_sd": float(g["critic_score"].std(ddof=1)) if len(g) > 1 else np.nan,
        "audience_score_sd": float(g["audience_score"].std(ddof=1)) if len(g) > 1 else np.nan,
        "gap_sd": float(g["score_gap"].std(ddof=1)) if len(g) > 1 else np.nan,
        "critic_higher_proportion": float((g["score_gap"] < 0).mean()),
        "audience_higher_proportion": float((g["score_gap"] > 0).mean()),
    }


def role_group_summary_v01(trajectory: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (case, role), g in trajectory.groupby(["case_study", "role_group"], sort=False):
        row = {
            "case_order": CASE_ORDER[case],
            "case_study": case,
            "role_group": role,
            "pure_role_comparison_supported": bool(g["pure_role_comparison_supported"].iloc[0]),
        }
        row.update(_group_summary(g))
        rows.append(row)
    out = pd.DataFrame(rows)
    out["role_order"] = out["role_group"].map(ROLE_ORDER)
    return out.sort_values(["case_order", "role_order"], kind="stable").drop(columns="role_order").reset_index(drop=True)


def pure_role_contrasts_v01(role_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for case, _pid in CASE_REGISTRY:
        g = role_summary[role_summary["case_study"].eq(case)].set_index("role_group")
        actor_n = int(g.loc["actor_only", "film_count"]) if "actor_only" in g.index else 0
        director_n = int(g.loc["director_only", "film_count"]) if "director_only" in g.index else 0
        supported = actor_n >= MIN_PURE_ROLE_FILMS and director_n >= MIN_PURE_ROLE_FILMS
        row = {
            "case_order": CASE_ORDER[case], "case_study": case,
            "actor_only_films": actor_n, "director_only_films": director_n,
            "pure_role_comparison_supported": bool(supported),
        }
        for col in ("critic_median", "audience_median", "gap_median", "absolute_gap_median"):
            row[f"director_minus_actor_{col}"] = (
                float(g.loc["director_only", col] - g.loc["actor_only", col]) if supported else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("case_order", kind="stable").reset_index(drop=True)


def transition_period_summary_v01(trajectory: pd.DataFrame) -> pd.DataFrame:
    d = trajectory[trajectory["role_group"].eq("actor_only")].copy()
    rows = []
    for (case, period), g in d.groupby(["case_study", "transition_period"], sort=False):
        row = {
            "case_order": CASE_ORDER[case], "case_study": case, "transition_period": period,
            "first_directing_year": int(g["first_directing_year"].iloc[0]),
            "actor_only_prepost_supported": bool(g["actor_only_prepost_supported"].iloc[0]),
        }
        row.update(_group_summary(g))
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["transition_order"] = out["transition_period"].map(TRANSITION_ORDER).fillna(99)
    return out.sort_values(["case_order", "transition_order"], kind="stable").drop(columns="transition_order").reset_index(drop=True)


def transition_contrasts_v01(transition_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for case, _pid in CASE_REGISTRY:
        g = transition_summary[transition_summary["case_study"].eq(case)].set_index("transition_period") if not transition_summary.empty else pd.DataFrame()
        before_n = int(g.loc["before", "film_count"]) if isinstance(g, pd.DataFrame) and "before" in g.index else 0
        after_n = int(g.loc["after", "film_count"]) if isinstance(g, pd.DataFrame) and "after" in g.index else 0
        supported = before_n >= MIN_TRANSITION_PERIOD_FILMS and after_n >= MIN_TRANSITION_PERIOD_FILMS
        first_year = np.nan
        if isinstance(g, pd.DataFrame) and len(g):
            first_year = int(g["first_directing_year"].iloc[0])
        row = {
            "case_order": CASE_ORDER[case], "case_study": case, "first_directing_year": first_year,
            "actor_only_before_films": before_n, "actor_only_after_films": after_n,
            "actor_only_prepost_supported": bool(supported),
        }
        for col in ("critic_median", "audience_median", "gap_median", "absolute_gap_median"):
            row[f"after_minus_before_{col}"] = (
                float(g.loc["after", col] - g.loc["before", col]) if supported else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("case_order", kind="stable").reset_index(drop=True)
