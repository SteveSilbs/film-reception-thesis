from __future__ import annotations

import pandas as pd

from dmc_thesis.phase5k_v03 import ci_spans_zero, figure_role_from_row

def test_ci_spans_zero():
    assert ci_spans_zero(-1, 2)
    assert ci_spans_zero(0, 0)
    assert not ci_spans_zero(0.1, 2)
    assert not ci_spans_zero(-2, -0.1)

def test_figure_role_primary_matched():
    role, _ = figure_role_from_row(pd.Series(["phase5k_v02_matched_contrasts"]))
    assert role == "main_text"

def test_figure_role_winner_prepost():
    role, _ = figure_role_from_row(pd.Series(["winner_prepost_distribution"]))
    assert role == "main_text"

def test_figure_role_category():
    role, _ = figure_role_from_row(pd.Series(["matched_category_results"]))
    assert role == "appendix"
