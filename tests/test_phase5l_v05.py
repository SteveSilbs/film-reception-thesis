from dmc_thesis.phase5l_v05 import chronological_stage, career_stage, bh_adjust, holm_adjust
import numpy as np

def test_chronological_stage():
    assert chronological_stage("25-29")=="young"
    assert chronological_stage("45-49")=="midlife"
    assert chronological_stage("70+")=="older"

def test_career_stage():
    assert career_stage(0)=="early"
    assert career_stage(9)=="early"
    assert career_stage(10)=="middle"
    assert career_stage(19)=="middle"
    assert career_stage(20)=="late"

def test_adjustments_bounds():
    p=np.array([0.001,0.02,0.2,0.9])
    assert np.all((bh_adjust(p)>=0)&(bh_adjust(p)<=1))
    assert np.all((holm_adjust(p)>=0)&(holm_adjust(p)<=1))
