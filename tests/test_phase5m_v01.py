import pandas as pd

from dmc_thesis.phase5m_v01 import (
    career_stage,
    debut_group,
    update_min_and_count,
)


def test_career_stage():
    assert career_stage(0) == "early"
    assert career_stage(9) == "early"
    assert career_stage(10) == "middle"
    assert career_stage(19) == "middle"
    assert career_stage(20) == "late"
    assert career_stage(-1) is None


def test_debut_group():
    assert debut_group(20) == "early_entrant"
    assert debut_group(25) == "early_entrant"
    assert debut_group(26) == "typical_entrant"
    assert debut_group(34) == "typical_entrant"
    assert debut_group(35) == "late_starter"
    assert debut_group(40) == "late_starter"


def test_update_min_and_count():
    rows = pd.DataFrame({
        "nconst": ["nm1", "nm1", "nm2"],
        "movie_year": [2005, 2000, 1999],
    })
    mins, counts = {}, {}
    update_min_and_count(mins, counts, rows, person_col="nconst", year_col="movie_year")
    assert mins == {"nm1": 2000, "nm2": 1999}
    assert counts == {"nm1": 2, "nm2": 1}

    rows2 = pd.DataFrame({
        "nconst": ["nm1", "nm2"],
        "movie_year": [1995, 2001],
    })
    update_min_and_count(mins, counts, rows2, person_col="nconst", year_col="movie_year")
    assert mins == {"nm1": 1995, "nm2": 1999}
    assert counts == {"nm1": 3, "nm2": 2}


def test_debut_group_late_boundary_still_frozen():
    assert debut_group(34) == "typical_entrant"
    assert debut_group(35) == "late_starter"
