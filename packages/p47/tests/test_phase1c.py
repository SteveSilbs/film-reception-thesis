from __future__ import annotations

import pandas as pd
import pytest

from dmc_thesis.phase1c import (
    PREFERRED_SPLIT_ID,
    attach_phase1c_outcomes_v01,
    build_design_freeze_payload_v01,
    build_split_candidate_diagnostics_v01,
    build_temporal_split_assignments_v01,
    inner_temporal_fold_diagnostics_v01,
    preprocessing_freeze_v01,
    preferred_split_adequacy_v01,
    TEMPORAL_SPLIT_CANDIDATES,
)


def _features(years):
    dates = [f"{y}-03-01" if int(y) == 2023 else f"{y}-06-01" for y in years]
    return pd.DataFrame({
        "film_id": [f"f{i}" for i in range(len(years))],
        "imdb_id": [f"tt{i:07d}" for i in range(len(years))],
        "release_date_us": pd.to_datetime(dates),
        "release_year_us": years,
        "runtime_minutes": [100] * len(years),
    })


def _phase0(features):
    # Repeating patterns cover all three directional classes and polarization states.
    critic, audience = [], []
    patterns = [(80, 55), (70, 70), (45, 75), (75, 55), (55, 75), (50, 50)]
    for i in range(len(features)):
        c, a = patterns[i % len(patterns)]
        critic.append(c); audience.append(a)
    return pd.DataFrame({"film_id": features["film_id"], "critic_score": critic, "audience_score": audience})


def test_outcome_attachment_does_not_copy_predictors():
    f = _features([2014, 2015, 2019])
    p = _phase0(f)
    out = attach_phase1c_outcomes_v01(f, p)
    assert "runtime_minutes" not in out.columns
    assert set(["score_gap", "gap_direction_class", "is_polarized"]).issubset(out.columns)
    assert len(out) == len(f)


def test_split_assignment_is_temporal_and_complete():
    f = _features([1970, 2014, 2015, 2018, 2019, 2023])
    spec = next(s for s in TEMPORAL_SPLIT_CANDIDATES if s["split_id"] == PREFERRED_SPLIT_ID)
    out = build_temporal_split_assignments_v01(f, split_spec=spec)
    assert out.set_index("release_year_us").loc[1970, "split"] == "train"
    assert out.set_index("release_year_us").loc[2015, "split"] == "validation"
    assert out.set_index("release_year_us").loc[2019, "split"] == "test"
    assert set(out["split"]) == {"train", "validation", "test"}


def test_split_assignment_fails_out_of_range_year():
    f = _features([1969, 2015, 2019])
    spec = next(s for s in TEMPORAL_SPLIT_CANDIDATES if s["split_id"] == PREFERRED_SPLIT_ID)
    with pytest.raises(ValueError, match="outside the frozen Phase 0 study window"):
        build_temporal_split_assignments_v01(f, split_spec=spec)


def test_preferred_adequacy_fails_small_validation():
    record = {
        "train_rows": 8000, "validation_rows": 100, "test_rows": 1000,
        "train_critic_higher_rows": 1000, "train_similar_reception_rows": 1000, "train_audience_higher_rows": 1000,
        "validation_critic_higher_rows": 100, "validation_similar_reception_rows": 100, "validation_audience_higher_rows": 100,
        "test_critic_higher_rows": 100, "test_similar_reception_rows": 100, "test_audience_higher_rows": 100,
        "validation_polarized_rows": 100, "validation_not_polarized_rows": 100,
        "test_polarized_rows": 100, "test_not_polarized_rows": 100,
    }
    ok, failures = preferred_split_adequacy_v01(record)
    assert not ok
    assert any("validation_rows" in x for x in failures)


def test_design_freeze_refuses_inadequate_preferred_split():
    record = {
        "train_rows": 10, "validation_rows": 10, "test_rows": 10,
        **{f"{s}_{c}_rows": 1 for s in ["train", "validation", "test"] for c in ["critic_higher", "similar_reception", "audience_higher"]},
        "validation_polarized_rows": 1, "validation_not_polarized_rows": 1,
        "test_polarized_rows": 1, "test_not_polarized_rows": 1,
    }
    with pytest.raises(ValueError, match="failed predeclared adequacy"):
        build_design_freeze_payload_v01(preferred_record=record, core_feature_names=["x"])


def test_preprocessing_rules_are_training_only_where_fitted():
    rules = preprocessing_freeze_v01()
    fitted = rules.loc[rules["fit_scope"].eq("training_fold_only")]
    assert not fitted.empty
    assert all("global" not in str(x).casefold() or "No global" in str(x) for x in fitted["rationale"])


def test_inner_folds_do_not_use_validation_or_test_era():
    # Synthetic one film per year is enough to prove the fold boundaries stay inside training.
    years = list(range(1970, 2024))
    f = _features(years)
    p = _phase0(f)
    outcomes = attach_phase1c_outcomes_v01(f, p)
    spec = next(s for s in TEMPORAL_SPLIT_CANDIDATES if s["split_id"] == PREFERRED_SPLIT_ID)
    assignments = build_temporal_split_assignments_v01(f, split_spec=spec)
    diag = inner_temporal_fold_diagnostics_v01(assignments, outcomes)
    assert len(diag) == 4
    assert all(int(x.split("-")[-1]) <= 2014 for x in diag["validation_years"])


def test_alternative_split_diagnostics_do_not_select_by_performance():
    # The output has a fixed preferred flag independent of any metric/model result.
    years = []
    for y in range(1970, 2024):
        years.extend([y] * 40)
    f = _features(years)
    p = _phase0(f)
    outcomes = attach_phase1c_outcomes_v01(f, p)
    diag = build_split_candidate_diagnostics_v01(f, outcomes)
    assert diag["preferred"].sum() == 1
    assert diag.loc[diag["preferred"], "split_id"].iloc[0] == PREFERRED_SPLIT_ID


def test_temporal_split_rejects_release_date_outside_phase0_window():
    features = _features([2000, 2016, 2020])
    features.loc[0, "release_date_us"] = pd.Timestamp("2025-10-12")
    features.loc[0, "release_year_us"] = 2025
    spec = next(s for s in TEMPORAL_SPLIT_CANDIDATES if s["split_id"] == PREFERRED_SPLIT_ID)
    with pytest.raises(ValueError, match="outside the frozen Phase 0 study window"):
        build_temporal_split_assignments_v01(features, split_spec=spec)
