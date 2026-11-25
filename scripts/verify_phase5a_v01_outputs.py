from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.reproducibility import verify_output_hash_manifest


def main() -> None:
    report_dir = ROOT / "reports" / "phase5a"
    manifest = report_dir / "phase5a_v01_output_hashes.json"
    verify_output_hash_manifest(manifest, relative_to=ROOT)

    freeze = json.loads((report_dir / "phase5a_v01_design_freeze.json").read_text(encoding="utf-8"))
    compliance = json.loads((report_dir / "phase5a_v01_design_compliance.json").read_text(encoding="utf-8"))
    folds = pd.read_csv(report_dir / "phase5a_v01_temporal_fold_registry.csv")
    predictors = pd.read_csv(report_dir / "phase5a_v01_predictor_set_registry.csv")
    atlas = pd.read_csv(report_dir / "phase5a_v01_reception_atlas_plan.csv")

    if not freeze.get("design_frozen"):
        raise ValueError("Phase 5A design freeze is not marked frozen")
    if len(folds) != 5 or int(folds["evaluation_year_end"].max()) != 2018:
        raise ValueError("Phase 5A temporal-fold registry is not the frozen five-fold 1970-2018 design")
    if folds["future_rows_allowed_in_fit"].astype(bool).any():
        raise ValueError("Phase 5A fold registry permits future rows in fit")
    if bool(compliance.get("v2_candidate_selection_may_access_2019_2023")):
        raise ValueError("Phase 5A improperly permits 2019-2023 candidate selection")
    if bool(compliance.get("historical_2019_2023_benchmark_is_independent_test")):
        raise ValueError("Phase 5A improperly calls the exposed benchmark independent")
    p1 = predictors.loc[predictors["predictor_set_id"].eq("P1_expanded64")]
    if len(p1) != 1 or int(p1.iloc[0]["base_feature_count"]) != 64:
        raise ValueError("Phase 5A expanded predictor set is not frozen at 64 Phase 1B base predictors")
    if len(atlas) != 15 or atlas["eligible_to_influence_v2_selection"].astype(bool).any():
        raise ValueError("Phase 5A Reception Atlas plan is incomplete or permitted to influence V2 selection")

    print("PASS — all Phase 5A v0.1 output hashes and design guardrails verified.")


if __name__ == "__main__":
    main()
