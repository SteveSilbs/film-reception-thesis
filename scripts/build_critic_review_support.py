from __future__ import annotations

from pathlib import Path
import json
import os
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.config import get_project_config
from dmc_thesis.reviews import aggregate_critic_review_support


def main() -> None:
    config = get_project_config(PROJECT_ROOT / "config" / "project.yaml")
    review_path = Path(
        os.environ.get(
            "RT_REVIEWS_CSV",
            PROJECT_ROOT / "data" / "raw" / config["source"]["raw_reviews_filename"],
        )
    )
    output = PROJECT_ROOT / "data" / "interim" / "phase0_rt_critic_review_support.csv.gz"
    audit_path = PROJECT_ROOT / "reports" / "phase0" / "phase0_critic_review_source_audit.json"

    aggregate, audit = aggregate_critic_review_support(review_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    aggregate.to_csv(output, index=False, compression="gzip")
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Wrote {output} ({len(aggregate):,} films)")
    print(f"Wrote {audit_path}")


if __name__ == "__main__":
    main()
