from __future__ import annotations

import numpy as np
import pandas as pd

CRITIC_PRE_REFRESH = "release_before_2018_critic_criteria_refresh"
CRITIC_POST_REFRESH = "release_on_or_after_2018_critic_criteria_refresh"
AUDIENCE_PRE_VERIFIED = "release_before_2019_verified_audience_launch"
AUDIENCE_POST_VERIFIED = "release_on_or_after_2019_verified_audience_launch"
MISSING_RELEASE_DATE = "missing_release_date"

JOINT_PRE_CRITIC_REFRESH = "pre_2018_critic_criteria_refresh"
JOINT_CRITIC_REFRESH_PRE_VERIFIED = "2018_critic_refresh_to_2019_verified_audience_launch"
JOINT_POST_VERIFIED = "post_2019_verified_audience_launch"


def add_rt_release_policy_indicators(
    df: pd.DataFrame,
    *,
    release_date_col: str,
    critic_criteria_refresh_date: str | pd.Timestamp,
    verified_audience_launch_date: str | pd.Timestamp,
) -> pd.DataFrame:
    """Add release-date policy-era proxies without asserting score provenance.

    The output describes whether a film's theatrical release occurred before or
    after documented Rotten Tomatoes policy changes. It does NOT establish which
    exact critic pool or audience-score variant produced a stored later snapshot
    score for that film.
    """
    result = df.copy()
    release = pd.to_datetime(result[release_date_col], errors="coerce")
    critic_date = pd.Timestamp(critic_criteria_refresh_date)
    audience_date = pd.Timestamp(verified_audience_launch_date)

    if critic_date >= audience_date:
        raise ValueError("Critic criteria refresh date must precede verified audience launch date.")

    critic_era = np.where(
        release.isna(),
        MISSING_RELEASE_DATE,
        np.where(release >= critic_date, CRITIC_POST_REFRESH, CRITIC_PRE_REFRESH),
    )
    audience_era = np.where(
        release.isna(),
        MISSING_RELEASE_DATE,
        np.where(release >= audience_date, AUDIENCE_POST_VERIFIED, AUDIENCE_PRE_VERIFIED),
    )
    joint_era = np.select(
        [
            release.isna(),
            release < critic_date,
            (release >= critic_date) & (release < audience_date),
            release >= audience_date,
        ],
        [
            MISSING_RELEASE_DATE,
            JOINT_PRE_CRITIC_REFRESH,
            JOINT_CRITIC_REFRESH_PRE_VERIFIED,
            JOINT_POST_VERIFIED,
        ],
        default=MISSING_RELEASE_DATE,
    )

    result["rt_critic_criteria_release_era"] = pd.Series(critic_era, index=result.index, dtype="string")
    result["rt_audience_verification_release_era"] = pd.Series(audience_era, index=result.index, dtype="string")
    result["rt_joint_policy_release_era"] = pd.Series(joint_era, index=result.index, dtype="string")
    result["release_on_or_after_critic_criteria_refresh"] = release.ge(critic_date).fillna(False)
    result["release_on_or_after_verified_audience_launch"] = release.ge(audience_date).fillna(False)
    return result
