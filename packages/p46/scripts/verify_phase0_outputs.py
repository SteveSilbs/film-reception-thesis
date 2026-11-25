from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.config import get_project_config
from dmc_thesis.reproducibility import verify_output_hash_manifest


def main() -> None:
    config = get_project_config(ROOT / "config" / "project.yaml")
    manifest = ROOT / "reports" / "phase0" / config["reproducibility"]["output_hash_manifest"]
    verify_output_hash_manifest(manifest, relative_to=ROOT)
    print(f"PASS — all Phase 0 output hashes match {manifest.name}.")


if __name__ == "__main__":
    main()
