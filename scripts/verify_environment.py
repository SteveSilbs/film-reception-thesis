from __future__ import annotations

import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "requirements-lock.txt"
PYTHON_VERSION_FILE = ROOT / ".python-version"


def parse_lock(path: Path) -> dict[str, str]:
    locked = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "==" not in line:
            raise ValueError(f"Unpinned requirement in lock file: {line}")
        name, version = line.split("==", 1)
        locked[name] = version
    return locked


def main() -> None:
    intended_python = PYTHON_VERSION_FILE.read_text(encoding="utf-8").strip()
    observed_python = sys.version.split()[0]
    problems = []
    if observed_python != intended_python:
        problems.append(f"Python: expected {intended_python}, observed {observed_python}")

    for package, expected in parse_lock(LOCK).items():
        try:
            observed = metadata.version(package)
        except metadata.PackageNotFoundError:
            observed = None
        if observed != expected:
            problems.append(f"{package}: expected {expected}, observed {observed}")

    if problems:
        print("Environment does not match requirements-lock.txt:")
        for problem in problems:
            print(" -", problem)
        raise SystemExit(1)

    print(f"PASS — environment matches {LOCK.name} and Python {intended_python}.")


if __name__ == "__main__":
    main()
