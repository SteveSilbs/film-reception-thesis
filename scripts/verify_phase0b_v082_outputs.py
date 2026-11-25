from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.reproducibility import verify_output_hash_manifest


def main() -> None:
    manifest = ROOT / "reports" / "phase0b" / "phase0b_v082_output_hashes.json"
    if not manifest.is_file():
        raise FileNotFoundError("Run scripts/build_phase0b_scope_audit_v082.py first.")
    verify_output_hash_manifest(manifest, relative_to=ROOT)
    print("PASS — all Phase 0B v0.8.2 output hashes match phase0b_v082_output_hashes.json.")


if __name__ == "__main__":
    main()
