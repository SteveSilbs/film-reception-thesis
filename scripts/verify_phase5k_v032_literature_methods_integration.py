from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports/phase5k/phase5k_v032_literature_methods_integration.json"

if not R.is_file():
    raise FileNotFoundError(R)

x = json.loads(R.read_text(encoding="utf-8-sig"))

assert x["version"] == "phase5k_literature_methods_integration_v0.3.2"
assert x["source_phase5k_tag"] == "phase5k-v0.3.1"

tag_commit = subprocess.check_output(
    ["git", "rev-parse", "phase5k-v0.3.1^{commit}"],
    cwd=ROOT,
    text=True,
).strip()

assert x["source_phase5k_commit"] == tag_commit
assert x["phase5k_matching_rules_modified"] is False
assert x["phase5k_samples_modified"] is False
assert x["phase5k_results_modified"] is False
assert x["reception_outcomes_read"] is False
assert x["new_reception_comparisons_performed"] == 0
assert x["estimator_model_fits_performed"] == 0
assert x["formal_null_hypothesis_tests_performed"] == 0
assert x["causal_claim_allowed"] is False

required_docs = [
    ROOT / "docs/literature_review_oscar_status_transition_v01.md",
    ROOT / "docs/phase5k_oscar_status_transition_methods_rationale_v01.md",
    ROOT / "PHASE5K_V0_3_2_LITERATURE_METHODS_README.txt",
]
for p in required_docs:
    assert p.is_file(), p

literature_text = required_docs[0].read_text(encoding="utf-8")
methods_text = required_docs[1].read_text(encoding="utf-8")

literature_normalized = " ".join(literature_text.casefold().split())
methods_normalized = " ".join(methods_text.casefold().split())

for phrase in [
    "sudden positive status shift",
    "tournament",
    "nonwinning nominees",
    "winner-versus-near-winner",
]:
    assert " ".join(phrase.casefold().split()) in literature_normalized, phrase

for phrase in [
    "adjacent-status comparison",
    "same-year/category",
    "does not establish causal exchangeability",
    "outcome-blind covariate-balance audit",
]:
    assert " ".join(phrase.casefold().split()) in methods_normalized, phrase

print(
    "PASS — Phase 5K v0.3.2 Jensen & Kim literature/methods integration "
    "verified; frozen samples/results unchanged and no causal claim authorized."
)
