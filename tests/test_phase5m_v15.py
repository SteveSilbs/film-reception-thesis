import pandas as pd

from dmc_thesis.phase5m_v15 import (
    assign_debut_cohort,
    derive_debut_year,
    require_constant_debut_within_person_role,
)


def test_derive_debut_year():
    y = derive_debut_year(
        pd.Series([2000, 2005]),
        pd.Series([10, 15]),
        integer_tolerance=1e-6,
    )
    assert y.tolist() == [1990, 1990]


def test_debut_cohort():
    cohorts = [
        {"label": "1970s", "min": 1970, "max": 1979},
        {"label": "1980s", "min": 1980, "max": 1989},
    ]
    assert assign_debut_cohort(1975, cohorts) == "1970s"
    assert assign_debut_cohort(1988, cohorts) == "1980s"
    assert assign_debut_cohort(1995, cohorts) is None


def test_constant_debut_invariant():
    d = pd.DataFrame({
        "person_id": ["p1", "p1", "p2"],
        "role": ["actor", "actor", "writer"],
        "film_key": ["f1", "f2", "f3"],
        "debut": [1990, 1990, 2001],
    })
    out = require_constant_debut_within_person_role(d, debut_col="debut")
    assert out["debut_year_invariant_ok"].all()


def test_invariant_failure():
    d = pd.DataFrame({
        "person_id": ["p1", "p1"],
        "role": ["actor", "actor"],
        "film_key": ["f1", "f2"],
        "debut": [1990, 1991],
    })
    try:
        require_constant_debut_within_person_role(d, debut_col="debut")
    except RuntimeError:
        return
    raise AssertionError("Expected nonconstant debut to fail closed.")
