import pandas as pd

from dmc_thesis.config import get_project_config
from dmc_thesis.phase0 import (
    add_phase0_eligibility_flags,
    audit_duplicate_ids,
    build_exclusion_reason_summary,
    build_population_first_ledger,
    candidate_cohort,
)
from dmc_thesis.schema import CANONICAL_SOURCE_COLUMNS


def _base_row(**updates):
    row = {column: None for column in CANONICAL_SOURCE_COLUMNS}
    row.update({
        "film_id": "a",
        "title": "A",
        "audience_score": 70,
        "critic_score": 60,
        "release_date_theaters": pd.Timestamp("2000-01-01"),
        "runtime_minutes": 100,
    })
    row.update(updates)
    return row


def test_phase0_population_flags_and_ledger_reconcile():
    config = get_project_config()
    rows = [
        _base_row(),
        _base_row(),  # redundant exact copy
        _base_row(film_id="old", title="Old", release_date_theaters=pd.Timestamp("1969-12-31")),
        _base_row(film_id="future", title="Future", release_date_theaters=pd.Timestamp("2023-04-13")),
        _base_row(film_id="miss", title="Miss", audience_score=None),
    ]
    df = pd.DataFrame(rows)
    audit, exact_ids, conflicts = audit_duplicate_ids(df, film_id_col="film_id")
    assert exact_ids == ["a"]
    assert conflicts == []
    flagged = add_phase0_eligibility_flags(df, config, conflicting_duplicate_ids=conflicts)
    ledger = build_population_first_ledger(flagged)
    cohort = candidate_cohort(flagged)
    reasons = build_exclusion_reason_summary(flagged)
    assert len(cohort) == 1
    assert cohort.iloc[0]["film_id"] == "a"
    assert ledger.iloc[-1]["remaining_n"] == 1
    assert reasons["rows"].sum() == len(df)


def test_conflicting_duplicate_is_flagged_not_silently_removed():
    config = get_project_config()
    df = pd.DataFrame([
        _base_row(film_id="x", title="X"),
        _base_row(film_id="x", title="X changed", audience_score=None, release_date_theaters=pd.NaT),
    ])
    _, exact_ids, conflicts = audit_duplicate_ids(df, film_id_col="film_id")
    assert exact_ids == []
    assert conflicts == ["x"]
    flagged = add_phase0_eligibility_flags(df, config, conflicting_duplicate_ids=conflicts)
    included = flagged.loc[flagged["phase0_included"]]
    assert len(included) == 1
    assert bool(included.iloc[0]["phase0_manual_review_required"])
