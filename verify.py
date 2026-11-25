"""Verify bytes in the original repository starter (Python 3)."""
import csv
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parent
failures = []
with (root / 'CHECKSUMS.csv').open(encoding='utf-8', newline='') as handle:
    rows = list(csv.DictReader(handle))
for row in rows:
    path = root / row['path']
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
        failures.append(row['path'])
if failures:
    raise SystemExit('Missing or changed files:\n' + '\n'.join(failures))
print(f'Verified {len(rows)} original files.')
