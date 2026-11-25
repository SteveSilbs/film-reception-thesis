from __future__ import annotations

import numpy as np
import pandas as pd

AUDIENCE_HIGHER = "audience_higher"
SIMILAR_RECEPTION = "similar_reception"
CRITIC_HIGHER = "critic_higher"

BOTH_POSITIVE = "both_positive"
BOTH_NEGATIVE = "both_negative"
AUDIENCE_POSITIVE_CRITICS_NEGATIVE = "audience_positive_critics_negative"
CRITICS_POSITIVE_AUDIENCE_NEGATIVE = "critics_positive_audience_negative"
NOT_POLARIZED = "not_polarized"

GAP_DIRECTION_ORDER = (CRITIC_HIGHER, SIMILAR_RECEPTION, AUDIENCE_HIGHER)
POLARITY_ORDER = (
    BOTH_POSITIVE,
    BOTH_NEGATIVE,
    AUDIENCE_POSITIVE_CRITICS_NEGATIVE,
    CRITICS_POSITIVE_AUDIENCE_NEGATIVE,
)


def score_gap(audience_score, critic_score):
    """Audience score minus critic score on the 0–100 scale."""
    return np.asarray(audience_score, dtype=float) - np.asarray(critic_score, dtype=float)


def classify_gap_direction(gap, threshold: float):
    """Classify score-gap direction without implying either group liked the film."""
    g = np.asarray(gap, dtype=float)
    out = np.full(g.shape, SIMILAR_RECEPTION, dtype=object)
    out[g > threshold] = AUDIENCE_HIGHER
    out[g < -threshold] = CRITIC_HIGHER
    return out


def classify_polarity(audience_score, critic_score, positive_threshold: float):
    """Classify whether critic/audience scores fall on the same side of the positivity threshold."""
    a = np.asarray(audience_score, dtype=float)
    c = np.asarray(critic_score, dtype=float)
    if a.shape != c.shape:
        raise ValueError("audience_score and critic_score must have matching shapes")

    valid = np.isfinite(a) & np.isfinite(c)
    out = np.full(a.shape, None, dtype=object)
    a_pos = a >= positive_threshold
    c_pos = c >= positive_threshold

    out[valid & a_pos & c_pos] = BOTH_POSITIVE
    out[valid & ~a_pos & ~c_pos] = BOTH_NEGATIVE
    out[valid & a_pos & ~c_pos] = AUDIENCE_POSITIVE_CRITICS_NEGATIVE
    out[valid & ~a_pos & c_pos] = CRITICS_POSITIVE_AUDIENCE_NEGATIVE
    return out


def polarization_direction(polarity_class):
    """Collapse four-way polarity into directional polarization or not-polarized."""
    p = np.asarray(polarity_class, dtype=object)
    out = np.full(p.shape, NOT_POLARIZED, dtype=object)
    out[p == AUDIENCE_POSITIVE_CRITICS_NEGATIVE] = AUDIENCE_POSITIVE_CRITICS_NEGATIVE
    out[p == CRITICS_POSITIVE_AUDIENCE_NEGATIVE] = CRITICS_POSITIVE_AUDIENCE_NEGATIVE
    out[pd.isna(p)] = None
    return out


def add_target_columns(
    df: pd.DataFrame,
    *,
    critic_col: str,
    audience_col: str,
    gap_threshold: float,
    positive_threshold: float,
    gap_output_col: str = "score_gap",
    gap_direction_output_col: str = "gap_direction_class",
) -> pd.DataFrame:
    """Single authoritative implementation for primary target construction."""
    result = df.copy()
    result[gap_output_col] = score_gap(result[audience_col], result[critic_col])
    result[gap_direction_output_col] = classify_gap_direction(
        result[gap_output_col], threshold=gap_threshold
    )
    result["polarity_class"] = classify_polarity(
        result[audience_col], result[critic_col], positive_threshold=positive_threshold
    )
    result["polarization_direction"] = polarization_direction(result["polarity_class"])
    result["is_polarized"] = result["polarization_direction"] != NOT_POLARIZED
    return result


def add_gap_sensitivity_columns(
    df: pd.DataFrame,
    *,
    gap_col: str,
    thresholds: list[int] | tuple[int, ...],
    prefix: str = "gap_direction_t",
) -> pd.DataFrame:
    """Add sensitivity-class columns using the same authoritative gap classifier."""
    result = df.copy()
    for threshold in thresholds:
        result[f"{prefix}{threshold}"] = classify_gap_direction(
            result[gap_col], threshold=threshold
        )
    return result


def add_configured_target_columns(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Build primary and sensitivity targets using project.yaml as the single source of truth."""
    target = config["target"]
    schema = config["schema"]
    result = add_target_columns(
        df,
        critic_col=schema["critic_score_column"],
        audience_col=schema["audience_score_column"],
        gap_threshold=target["primary_gap_threshold_points"],
        positive_threshold=target["positive_score_threshold_points"],
    )
    result = add_gap_sensitivity_columns(
        result,
        gap_col="score_gap",
        thresholds=target["sensitivity_gap_thresholds_points"],
    )
    return result
