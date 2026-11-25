import pandas as pd
import pytest

from dmc_thesis.phase5f import (
    ENTITY_TYPES, rank1_champions_v01, reception_map_data_v01,
    top10_rankings_v01, validate_phase5f_input_v01,
)


def _rankings():
    rows=[]
    for et in ENTITY_TYPES:
        for i in range(1, 13):
            rows.append({
                "entity_type":et,"entity_id":f"{et}-{i}","entity_name":f"{et} {i}","entity_source":"x",
                "film_count":i+4,"mean_critic_score":40+i,"mean_audience_score":50+i,
                "mean_signed_gap":10.0,"mean_absolute_gap":10.0,
                "adjusted_mean_absolute_gap":40-i,"adjusted_joint_mean_score":30+i,
                "adjusted_joint_min_score":70-i,"divisiveness_rank":i,
                "highest_joint_rank":i,"lowest_joint_rank":i,
                "bootstrap_top10_divisiveness_probability":0.5,
                "bootstrap_top10_high_probability":0.5,"bootstrap_bottom10_probability":0.5,
                "principal_support_eligible":True,
            })
    return pd.DataFrame(rows)


def test_validate_accepts_five_frozen_entity_types():
    audit=validate_phase5f_input_v01(_rankings())
    assert audit.entity_types==5 and audit.entity_rows==60


def test_validate_rejects_support_ineligible_row():
    df=_rankings(); df.loc[0,"principal_support_eligible"]=False
    with pytest.raises(ValueError, match="principal-support"):
        validate_phase5f_input_v01(df)


def test_map_data_uses_raw_mean_difference():
    out=reception_map_data_v01(_rankings())
    assert (out["audience_minus_critic_mean"]==10).all()
    assert set(out["mean_reception_direction"])=={"audience_higher"}


def test_map_data_rejects_gap_drift():
    df=_rankings(); df.loc[0,"mean_signed_gap"]=9
    with pytest.raises(ValueError, match="mean_signed_gap"):
        reception_map_data_v01(df)


def test_top10_reuses_existing_ranks():
    out=top10_rankings_v01(_rankings())
    assert len(out)==5*3*10
    assert out["rank"].between(1,10).all()


def test_rank1_champions_has_fifteen_rows():
    champions=rank1_champions_v01(top10_rankings_v01(_rankings()))
    assert len(champions)==15
    assert (champions["rank"]==1).all()
