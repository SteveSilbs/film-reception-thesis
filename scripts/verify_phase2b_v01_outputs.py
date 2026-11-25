from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.reproducibility import verify_output_hash_manifest


def main() -> None:
    manifest = ROOT / "reports" / "phase2b" / "phase2b_v01_output_hashes.json"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    verify_output_hash_manifest(manifest, relative_to=ROOT)
    print("PASS — all Phase 2B v0.1 output hashes match phase2b_v01_output_hashes.json.")


if __name__ == "__main__":
    main()
