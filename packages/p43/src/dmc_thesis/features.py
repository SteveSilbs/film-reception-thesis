DEFAULT_NUMERIC = ["runtime_minutes", "budget_usd", "release_year"]
DEFAULT_CATEGORICAL = ["mpa_rating", "genre_primary", "distributor", "release_month"]

def assert_no_known_leakage(columns):
    forbidden = [
        "critic_score", "audience_score", "score_gap", "gap_direction_class", "polarity_class", "is_polarized", "polarization_direction",
        "review_text", "review_count", "archived_critic_review", "archived_tomatometer", "final_box_office", "award"
    ]
    hits = [c for c in columns if any(x in c.lower() for x in forbidden)]
    if hits:
        raise ValueError(f"Potential target leakage columns found: {hits}")
