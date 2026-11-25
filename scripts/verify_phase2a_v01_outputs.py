from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.reproducibility import verify_output_hash_manifest


def main() -> None:
    manifest = ROOT / "reports" / "phase2a" / "phase2a_v01_output_hashes.json"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Missing {manifest}. Run scripts/build_phase2a_inner_validation_v01.py first."
        )
    verify_output_hash_manifest(manifest, relative_to=ROOT)
    print("PASS — all Phase 2A v0.1 output hashes match phase2a_v01_output_hashes.json.")


if __name__ == "__main__":
    main()
