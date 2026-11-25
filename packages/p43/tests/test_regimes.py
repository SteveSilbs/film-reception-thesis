import pandas as pd

from dmc_thesis.regimes import (
    AUDIENCE_POST_VERIFIED,
    AUDIENCE_PRE_VERIFIED,
    CRITIC_POST_REFRESH,
    CRITIC_PRE_REFRESH,
    JOINT_CRITIC_REFRESH_PRE_VERIFIED,
    JOINT_POST_VERIFIED,
    JOINT_PRE_CRITIC_REFRESH,
    MISSING_RELEASE_DATE,
    add_rt_release_policy_indicators,
)


def test_rt_policy_release_era_boundaries_are_inclusive_on_change_date():
    df = pd.DataFrame({
        "release_date_theaters": pd.to_datetime([
            "2018-08-27",
            "2018-08-28",
            "2019-05-22",
            "2019-05-23",
            None,
        ])
    })
    out = add_rt_release_policy_indicators(
        df,
        release_date_col="release_date_theaters",
        critic_criteria_refresh_date="2018-08-28",
        verified_audience_launch_date="2019-05-23",
    )

    assert out["rt_critic_criteria_release_era"].tolist() == [
        CRITIC_PRE_REFRESH,
        CRITIC_POST_REFRESH,
        CRITIC_POST_REFRESH,
        CRITIC_POST_REFRESH,
        MISSING_RELEASE_DATE,
    ]
    assert out["rt_audience_verification_release_era"].tolist() == [
        AUDIENCE_PRE_VERIFIED,
        AUDIENCE_PRE_VERIFIED,
        AUDIENCE_PRE_VERIFIED,
        AUDIENCE_POST_VERIFIED,
        MISSING_RELEASE_DATE,
    ]
    assert out["rt_joint_policy_release_era"].tolist() == [
        JOINT_PRE_CRITIC_REFRESH,
        JOINT_CRITIC_REFRESH_PRE_VERIFIED,
        JOINT_CRITIC_REFRESH_PRE_VERIFIED,
        JOINT_POST_VERIFIED,
        MISSING_RELEASE_DATE,
    ]


def test_rt_policy_flags_do_not_claim_snapshot_score_provenance():
    df = pd.DataFrame({"release_date_theaters": pd.to_datetime(["2000-01-01", "2020-01-01"])})
    out = add_rt_release_policy_indicators(
        df,
        release_date_col="release_date_theaters",
        critic_criteria_refresh_date="2018-08-28",
        verified_audience_launch_date="2019-05-23",
    )
    forbidden = {"verified_audience_score", "critic_score_regime", "audience_score_regime"}
    assert forbidden.isdisjoint(out.columns)
