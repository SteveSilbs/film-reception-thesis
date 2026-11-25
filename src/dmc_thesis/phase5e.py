from __future__ import annotations

import json
from typing import Iterable

import pandas as pd

PHASE5E_V01_VERSION = "definitive_model_v2_analysis_package_v0.1"
HISTORICAL_BENCHMARK_LABEL = "previously_exposed_post_primary_historical_benchmark"


def validate_phase5e_handoff_v01(
    phase5d_summary: dict,
    phase5d_compliance: dict,
    phase5er_summary: dict,
    phase5er_compliance: dict,
) -> None:
    if phase5d_summary.get("historical_benchmark_status") != HISTORICAL_BENCHMARK_LABEL:
        raise ValueError("Phase 5E requires the correctly labeled Phase 5D historical benchmark")
    if bool(phase5d_summary.get("retuning_after_historical_benchmark_allowed")):
        raise ValueError("Phase 5E cannot proceed if post-benchmark retuning is allowed")
    if bool(phase5d_summary.get("phase5c_frozen_specifications_changed")):
        raise ValueError("Phase 5E requires unchanged frozen Phase 5C V2 specifications")
    if not bool(phase5d_summary.get("prospective_future_data_required_for_new_independent_v2_test")):
        raise ValueError("Phase 5E requires prospective data for a new independent V2 test claim")
    for key in ["hyperparameter_search_performed", "candidate_reselection_performed", "phase5c_frozen_v2_specifications_modified"]:
        if bool(phase5d_compliance.get(key)):
            raise ValueError(f"Phase 5E found forbidden Phase 5D modeling action: {key}")
    if not bool(phase5er_summary.get("reception_atlas_executed_after_model_v2_freeze")):
        raise ValueError("Phase 5E requires the completed post-freeze Reception Atlas")
    if bool(phase5er_summary.get("reception_atlas_influenced_model_v2_selection")):
        raise ValueError("Phase 5E-R may not influence Model V2 selection")
    if bool(phase5er_compliance.get("production_company_substituted_with_distributor")):
        raise ValueError("Phase 5E prohibits distributor substitution for production company")


def model_v2_final_performance_table_v01(
    phase5c_paired: pd.DataFrame,
    phase5d_paired: pd.DataFrame,
) -> pd.DataFrame:
    required_c = {"task_id", "primary_metric_name", "m0_primary_metric", "v2_primary_metric", "improvement_positive_delta", "improvement_ci95_low", "improvement_ci95_high"}
    required_d = {"task_id", "primary_metric_name", "v1_primary_metric", "v2_primary_metric", "improvement_positive_delta", "improvement_ci95_low", "improvement_ci95_high"}
    if missing := required_c - set(phase5c_paired.columns):
        raise ValueError(f"Phase 5E Phase 5C paired table missing: {sorted(missing)}")
    if missing := required_d - set(phase5d_paired.columns):
        raise ValueError(f"Phase 5E Phase 5D paired table missing: {sorted(missing)}")
    c = phase5c_paired[list(required_c)].rename(columns={
        "m0_primary_metric": "development_v1_metric",
        "v2_primary_metric": "development_v2_metric",
        "improvement_positive_delta": "development_improvement",
        "improvement_ci95_low": "development_improvement_ci95_low",
        "improvement_ci95_high": "development_improvement_ci95_high",
    })
    d = phase5d_paired[list(required_d)].rename(columns={
        "primary_metric_name": "benchmark_primary_metric_name",
        "v1_primary_metric": "historical_v1_metric",
        "v2_primary_metric": "historical_v2_metric",
        "improvement_positive_delta": "historical_improvement",
        "improvement_ci95_low": "historical_improvement_ci95_low",
        "improvement_ci95_high": "historical_improvement_ci95_high",
    })
    out = c.merge(d, on="task_id", how="inner", validate="one_to_one")
    if len(out) != 3:
        raise ValueError("Phase 5E expected exactly three task rows")
    if (out["primary_metric_name"].astype(str) != out["benchmark_primary_metric_name"].astype(str)).any():
        raise ValueError("Phase 5C and Phase 5D primary metrics disagree")
    out = out.drop(columns=["benchmark_primary_metric_name"])
    out["development_direction_preserved_on_historical_benchmark"] = (
        (out["development_improvement"] > 0) == (out["historical_improvement"] > 0)
    )
    out["historical_ci_excludes_zero"] = (
        (out["historical_improvement_ci95_low"] > 0) | (out["historical_improvement_ci95_high"] < 0)
    )
    out["historical_benchmark_status"] = HISTORICAL_BENCHMARK_LABEL
    out["new_independent_test_claim_allowed"] = False
    return out.sort_values("task_id", kind="stable").reset_index(drop=True)


def frozen_specification_table_v01(frozen_v2: dict) -> pd.DataFrame:
    specs = frozen_v2.get("selected_specifications", {})
    rows = []
    for task_id, spec in sorted(specs.items()):
        params = spec.get("params", {}) or {}
        rows.append({
            "task_id": task_id,
            "candidate_id": spec.get("candidate_id"),
            "predictor_set_id": spec.get("predictor_set_id"),
            "model_id": spec.get("model_id"),
            "config_id": spec.get("config_id"),
            "learning_rate": params.get("learning_rate"),
            "max_leaf_nodes": params.get("max_leaf_nodes"),
            "l2_regularization": params.get("l2_regularization"),
            "max_iter": params.get("max_iter"),
            "early_stopping": params.get("early_stopping"),
            "post_benchmark_retuning_allowed": False,
        })
    if len(rows) != 3:
        raise ValueError("Phase 5E requires three frozen task-specific V2 specifications")
    return pd.DataFrame(rows)


def diagnostic_findings_registry_v01(phase5b_summary: dict, phase5d_paired: pd.DataFrame) -> pd.DataFrame:
    task_map = {r.task_id: r for r in phase5d_paired.itertuples(index=False)}
    rows = [
        {"finding_id": "D01", "finding": "predictor_redundancy_audited", "value": phase5b_summary.get("predictor_association_pairs"), "interpretation": "Redundancy was measured target-blind and used only where frozen."},
        {"finding_id": "D02", "finding": "best_explicit_interaction_mean_mae_improvement", "value": phase5b_summary.get("largest_mean_temporal_interaction_mae_improvement"), "interpretation": "Explicit pairwise interaction gains were small in the Phase 5B companion analysis."},
        {"finding_id": "D03", "finding": "rarity_vs_absolute_error_spearman_rho", "value": phase5b_summary.get("rarity_regression_error_spearman_rho"), "interpretation": "Aggregate feature-space rarity was not a strong explanation of V1 regression error."},
        {"finding_id": "D04", "finding": "core37_ols_r2", "value": phase5b_summary.get("parametric_core37_r2"), "interpretation": "A simple additive parametric companion explained a limited share of score-gap variance."},
        {"finding_id": "D05", "finding": "cooks_d_rows_above_4_over_n", "value": phase5b_summary.get("parametric_high_cooks_d_rows"), "interpretation": "Influential observations are nontrivial in the classical companion and are retained rather than deleted."},
        {"finding_id": "D06", "finding": "distributor_mixed_effects_eligibility", "value": phase5b_summary.get("mixed_effects_support_status"), "interpretation": "Repeated distributor structure was adequate for an exploratory variance-components analysis."},
    ]
    for task_id, label in [
        ("primary_gap_direction_t10", "primary_direction_transport"),
        ("secondary_polarization_binary", "polarization_transport"),
        ("secondary_score_gap_regression", "score_gap_transport"),
    ]:
        r = task_map[task_id]
        rows.append({
            "finding_id": f"T_{task_id}",
            "finding": label,
            "value": float(r.improvement_positive_delta),
            "interpretation": "Positive values favor V2; paired 95% bootstrap uncertainty must accompany interpretation.",
        })
    return pd.DataFrame(rows)


def methods_analysis_audit_v01() -> pd.DataFrame:
    return pd.DataFrame([
        {"stage": "Phase 5A", "role": "Model V2 design freeze", "estimator_fits": 0, "selection_eligible_fits": 0, "uses_2019_2023": False, "status": "closed"},
        {"stage": "Phase 5B", "role": "development-only diagnostics", "estimator_fits": 15, "selection_eligible_fits": 0, "uses_2019_2023": False, "status": "closed"},
        {"stage": "Phase 5C", "role": "frozen temporal candidate competition", "estimator_fits": 744, "selection_eligible_fits": 744, "uses_2019_2023": False, "status": "closed_frozen_v2_selected"},
        {"stage": "Phase 5D", "role": "one-time previously exposed historical benchmark", "estimator_fits": 3, "selection_eligible_fits": 0, "uses_2019_2023": True, "status": "closed_no_retuning"},
        {"stage": "Phase 5E-R", "role": "post-freeze target-derived descriptive atlas", "estimator_fits": 0, "selection_eligible_fits": 0, "uses_2019_2023": True, "status": "descriptive_only"},
        {"stage": "Phase 5E", "role": "definitive synthesis and reporting freeze", "estimator_fits": 0, "selection_eligible_fits": 0, "uses_2019_2023": True, "status": "reporting_closeout"},
    ])


def limitations_registry_v01() -> pd.DataFrame:
    rows = [
        ("L01", "predictive_not_causal", "All model and Atlas relationships are predictive/descriptive associations, not causal effects.", "Use associative/predictive wording throughout; do not attribute changes in reception to predictors or ranked entities.", "Phase 5A design freeze; Phase 5E-R protocol", "material"),
        ("L02", "historical_benchmark_exposure", "The 2019-2023 period was already consumed by Model V1 and is only a previously exposed post-primary historical benchmark for V2.", "Never describe the Phase 5D comparison as a new independent final test.", "Phase 5D paired historical benchmark", "material"),
        ("L03", "prospective_confirmation", "A new independent V2 test claim requires genuinely new prospective data.", "Treat V2 as historically benchmarked but not prospectively confirmed.", "Phase 5D post-benchmark lock", "material"),
        ("L04", "modest_v2_gain", "V2 improvements are modest and historical paired bootstrap intervals may include zero.", "Report point differences with paired intervals and avoid claiming proven superiority.", "Phase 5D paired historical benchmark", "material"),
        ("L05", "polarization_ceiling", "Polarization balanced accuracy remains close to chance and did not show favorable transport.", "Present polarization as weakly predictable under the available target-free feature set.", "Phase 5C/5D polarization results", "material"),
        ("L06", "temporal_drift", "Exact score-gap prediction deteriorates in later eras and temporal transport remains a central limitation.", "Keep temporal validation and historical-period performance central to interpretation.", "Phase 3B drift analyses; Phase 5C/5D transport", "material"),
        ("L07", "outcome_measurement", "Rotten Tomatoes critic and audience scores are snapshot outcomes with unequal and incompletely observed measurement support.", "Interpret the targets as source-snapshot reception measurements rather than noiseless latent sentiment.", "Phase 0 snapshot boundary; Phase 4A limitations", "material"),
        ("L08", "critic_review_support", "Critic-review support varies across films and audience-rating count is unavailable in the paired source.", "Do not imply equal outcome precision across films; retain support-sensitive diagnostics.", "Phase 3B review-support analyses", "material"),
        ("L09", "unobserved_signal", "Cultural context, marketing, fandom, controversy, and other latent factors may be absent from target-free metadata.", "Frame the observed predictive ceiling as conditional on the available pre-release metadata.", "Phase 5B diagnostics and residual evidence", "material"),
        ("L10", "entity_credit_overlap", "Actor, genre, writer, director, and production-company Atlas groups overlap; entity rankings are not mutually exclusive experimental groups.", "Do not interpret differences between Atlas entities as independent treatment contrasts.", "Phase 5E-R entity-film bridge", "material"),
        ("L11", "principal_cast_scope", "Actor rankings use IMDb principal-cast credits rather than every credited performer.", "Label actor results as principal-cast rankings and avoid generalizing to all credited performers.", "Phase 1A person links; Phase 5E-R source audit", "moderate"),
        ("L12", "production_company_enrichment", "Production companies come from a post-freeze TMDb details enrichment and are not silently replaced by distributor.", "Report TMDb as the production-company source and keep distributor conceptually separate.", "Phase 5E-R production-company source snapshot", "material"),
        ("L13", "ranking_support", "Entity rankings depend on frozen minimum-film support thresholds and shrinkage choices; sensitivity tables should accompany headline ranks.", "Show film counts and threshold-sensitivity results with headline entity rankings.", "Phase 5E-R support audit and sensitivity registry", "material"),
        ("L14", "ranking_uncertainty", "Close entity ranks can be unstable; bootstrap top/bottom-10 probabilities and intervals should be emphasized over ordinal rank alone.", "Avoid overinterpreting small ordinal rank differences without bootstrap support.", "Phase 5E-R bootstrap rank stability", "material"),
        ("L15", "multiple_genres", "A film may contribute to multiple genre groups; genre results therefore describe overlapping classifications.", "Do not treat genre observations as mutually exclusive independent groups.", "Phase 5E-R genre bridge", "moderate"),
        ("L16", "era_composition", "Long-run entity averages can reflect era composition; era-adjusted descriptive estimates are provided but do not create causal control.", "Use era-adjusted values as robustness/context rather than causal adjustment.", "Phase 5E-R era-standardized Atlas statistics", "material"),
        ("L17", "model_family_scope", "The V2 competition is broad within the frozen design but does not exhaust every possible algorithm, data source, or representation.", "Limit conclusions to the tested candidate families and available predictors.", "Phase 5A candidate registry; Phase 5C competition", "moderate"),
    ]
    return pd.DataFrame(rows, columns=["limitation_id", "category", "limitation", "reporting_implication", "primary_evidence_source", "severity"])


def merge_limitations_registries_v01(phase4a_limits: pd.DataFrame, phase5e_limits: pd.DataFrame) -> pd.DataFrame:
    if "limitation_id" not in phase4a_limits.columns:
        out = phase5e_limits.copy()
        out["source_phase"] = "Phase5E"
        return out
    old = phase4a_limits.copy()
    old["source_phase"] = "Phase4A"
    old["limitation_id"] = "P4A_" + old["limitation_id"].astype(str)
    new = phase5e_limits.copy()
    new["source_phase"] = "Phase5E"
    all_columns = list(dict.fromkeys([*old.columns.tolist(), *new.columns.tolist()]))
    out = pd.concat(
        [old.reindex(columns=all_columns), new.reindex(columns=all_columns)],
        ignore_index=True,
    ).drop_duplicates(["category", "limitation"], keep="last")
    return out.reset_index(drop=True)


def research_question_evidence_matrix_v01() -> pd.DataFrame:
    return pd.DataFrame([
        {"rq_id": "RQ1", "research_question": "Can target-free film/release metadata predict directional critic-audience disagreement?", "primary_evidence": "Phase 5C temporal competition + Phase 5D historical benchmark", "supported_conclusion": "Yes, modestly; interaction-augmented V2 improved point performance but historical uncertainty includes no improvement."},
        {"rq_id": "RQ2", "research_question": "Can target-free metadata predict the continuous RT audience-minus-critic score gap?", "primary_evidence": "Phase 5C expanded64 regression + Phase 5D historical MAE", "supported_conclusion": "Expanded metadata yields a modest MAE reduction, but substantial residual error and temporal deterioration remain."},
        {"rq_id": "RQ3", "research_question": "Can target-free metadata discriminate polarized films?", "primary_evidence": "Phase 5C redundancy-controlled classifier + Phase 5D historical balanced accuracy", "supported_conclusion": "Only weakly; the historical V2 result did not improve on V1 and remains close to chance."},
        {"rq_id": "RQ4", "research_question": "What structural factors help explain model successes and failures?", "primary_evidence": "Phase 5B redundancy, interaction, rarity, influence, subgroup, robust, adjusted, and mixed-effects diagnostics", "supported_conclusion": "No single diagnostic explains the ceiling; omitted signal, temporal instability, measurement noise, and idiosyncratic response remain plausible contributors."},
        {"rq_id": "RQ5", "research_question": "Which creative contributors, genres, and production companies are most divisive, highest-rated, and lowest-rated by both constituencies?", "primary_evidence": "Phase 5E-R Reception & Divisiveness Atlas", "supported_conclusion": "Post-freeze descriptive rankings identify recurring entities with reliability adjustment, support thresholds, bootstrap uncertainty, and era-adjusted context; they are noncausal."},
        {"rq_id": "RQ6", "research_question": "Did the diagnostically informed Model V2 materially supersede Model V1?", "primary_evidence": "Paired Phase 5C development and Phase 5D historical comparisons", "supported_conclusion": "V2 is a modest refinement rather than a decisive breakthrough; gains are task-specific and not uniformly transportable."},
    ])


def results_registry_v01(
    final_performance: pd.DataFrame,
    frozen_specs: pd.DataFrame,
    atlas_rankings: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    rows: list[dict[str, object]] = []
    for r in final_performance.itertuples(index=False):
        for period, v1, v2, delta, lo, hi in [
            ("development_1970_2018", r.development_v1_metric, r.development_v2_metric, r.development_improvement, r.development_improvement_ci95_low, r.development_improvement_ci95_high),
            ("historical_benchmark_2019_2023", r.historical_v1_metric, r.historical_v2_metric, r.historical_improvement, r.historical_improvement_ci95_low, r.historical_improvement_ci95_high),
        ]:
            rows.append({"result_family": "model_v2_performance", "result_key": f"{r.task_id}.{period}", "entity_type": "task", "entity": r.task_id, "metric": r.primary_metric_name, "v1_value": v1, "v2_value": v2, "improvement_positive_delta": delta, "ci95_low": lo, "ci95_high": hi, "reporting_status": HISTORICAL_BENCHMARK_LABEL if "historical" in period else "development_temporal_selection_evidence"})
    for r in frozen_specs.itertuples(index=False):
        rows.append({"result_family": "frozen_v2_specification", "result_key": f"{r.task_id}.selected_candidate", "entity_type": "task", "entity": r.task_id, "metric": "candidate_id", "v1_value": pd.NA, "v2_value": r.candidate_id, "improvement_positive_delta": pd.NA, "ci95_low": pd.NA, "ci95_high": pd.NA, "reporting_status": "frozen_before_historical_benchmark"})
    for entity_type in sorted(atlas_rankings["entity_type"].unique()):
        work = atlas_rankings.loc[atlas_rankings["entity_type"].eq(entity_type)]
        for family, rank_col, metric_col in [
            ("divisiveness", "divisiveness_rank", "adjusted_mean_absolute_gap"),
            ("highest_joint_reception", "highest_joint_rank", "adjusted_joint_min_score"),
            ("lowest_joint_reception", "lowest_joint_rank", "adjusted_joint_mean_score"),
        ]:
            top = work.sort_values([rank_col, "entity_name"], kind="stable").head(15)
            for r in top.itertuples(index=False):
                rows.append({"result_family": f"atlas_{family}", "result_key": f"{entity_type}.{family}.rank_{getattr(r, rank_col)}", "entity_type": entity_type, "entity": r.entity_name, "metric": metric_col, "v1_value": pd.NA, "v2_value": getattr(r, metric_col), "improvement_positive_delta": pd.NA, "ci95_low": pd.NA, "ci95_high": pd.NA, "reporting_status": "post_freeze_descriptive_noncausal"})
    df = pd.DataFrame(rows)
    payload = {
        "phase": PHASE5E_V01_VERSION,
        "registry_rows": int(len(df)),
        "model_v2_tasks": final_performance.set_index("task_id").to_dict(orient="index"),
        "atlas_entity_types": sorted(atlas_rankings["entity_type"].unique().tolist()),
        "historical_benchmark_status": HISTORICAL_BENCHMARK_LABEL,
        "new_independent_v2_test_claim_allowed": False,
    }
    return df, payload


def statistical_results_interpretation_guide_v01() -> str:
    return """# Phase 5E statistical-results interpretation guide\n\nThis is an internal reporting guide, **not submission-ready thesis prose**.\n\n## Model V2 performance\n\nUse **predictive improvement** or **paired performance difference**. Do not say that V2 is proven superior when the paired 95% bootstrap interval includes zero. The 2019–2023 comparison must always be called a **previously exposed post-primary historical benchmark**, never a new independent final test.\n\nFor the primary directional classifier, describe a small point improvement that transported in the favorable direction, with uncertainty spanning no improvement. For continuous score-gap regression, describe a modest MAE reduction with similarly uncertain transport. For polarization, emphasize that V2 did not improve historically and balanced accuracy remains close to chance.\n\n## Diagnostic evidence\n\nThe Phase 5B analyses diagnose structure; they do not establish causal mechanisms. Prefer wording such as **associated with**, **consistent with**, **suggests**, and **does not support a simple explanation**. Do not interpret Cook's D from the OLS companion as HGB influence.\n\n## Reception & Divisiveness Atlas\n\nAtlas rankings are descriptive and post-freeze. Divisiveness is principally the reliability-adjusted mean absolute audience-minus-critic gap. Highest joint reception prioritizes the reliability-adjusted minimum of mean critic and audience scores; lowest joint reception prioritizes the reliability-adjusted joint mean with joint maximum as a stringent both-low diagnostic.\n\nDo not call an actor, director, writer, genre, or company objectively best/worst. State that its **films in this corpus** had the indicated average RT reception. Report film count and bootstrap uncertainty with headline ranks. Close ranks should not be overstated.\n\nProduction company is TMDb post-freeze enrichment and is never synonymous with distributor. Actor means IMDb principal cast only. Genres overlap.\n\n## Causal language to avoid\n\nAvoid: causes audiences to disagree, makes films divisive, improves ratings, harms reception, critics prefer because of.\n\nPrefer: is associated with larger observed critic-audience gaps, had higher/lower average RT scores in the corpus, remained highly ranked across the stated support thresholds, showed a directional predictive association.\n"""
