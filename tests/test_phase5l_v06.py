import pandas as pd
from dmc_thesis.phase5l_v06 import effect_magnitude, sig_bool

def test_effect_magnitude():
    assert effect_magnitude(0.05)=="small"
    assert effect_magnitude(0.12)=="modest"
    assert effect_magnitude(0.25)=="larger"

def test_sig_bool():
    assert sig_bool(True) is True
    assert sig_bool("true") is True
    assert sig_bool("False") is False
