from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "01_phase0_rt_corpus_audit.ipynb"
EXECUTED = ROOT / "reports" / "phase0" / "phase0_executed_notebook.ipynb"


def run_checked(*args: str) -> None:
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main() -> None:
    # Strict rebuild order: environment -> tests -> notebook -> output-integrity verification.
    run_checked("scripts/verify_environment.py")
    subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, check=True)

    nb = nbformat.read(NOTEBOOK, as_version=4)
    client = NotebookClient(nb, timeout=900, kernel_name="python3", allow_errors=False)
    client.execute(cwd=str(NOTEBOOK.parent))
    EXECUTED.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, EXECUTED)

    run_checked("scripts/verify_phase0_outputs.py")
    print(f"PASS — strict Phase 0 rebuild complete. Executed notebook: {EXECUTED}")


if __name__ == "__main__":
    main()
