from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.reproducibility import verify_output_hash_manifest


def main() -> None:
    manifest = ROOT / "reports" / "phase4a" / "phase4a_v01_output_hashes.json"
    verify_output_hash_manifest(manifest, relative_to=ROOT)
    print("PASS — all Phase 4A v0.1.1 output hashes match phase4a_v01_output_hashes.json.")


if __name__ == "__main__":
    main()
