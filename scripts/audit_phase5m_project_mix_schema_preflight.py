from pathlib import Path
import pandas as pd

roots = [
    Path("reports"),
    Path("data/processed"),
    Path("data/interim"),
    Path("data/derived"),
]

terms = [
    "genre", "budget", "franchise", "sequel", "series", "collection",
    "studio", "distributor", "production", "company",
    "runtime", "country", "language", "rating", "mpaa",
    "cast", "director", "writer", "producer", "crew",
    "collab", "star", "billing"
]

join_terms = [
    "film_key", "imdb", "tconst", "title", "release_year", "year"
]

rows = []

for root in roots:
    if not root.exists():
        continue

    for p in root.rglob("*"):
        if not p.is_file():
            continue

        name = p.name.lower()
        try:
            if name.endswith(".csv") or name.endswith(".csv.gz"):
                cols = list(pd.read_csv(p, nrows=0).columns)
            elif name.endswith(".parquet"):
                import pyarrow.parquet as pq
                cols = pq.ParquetFile(p).schema.names
            else:
                continue
        except Exception:
            continue

        candidates = [
            c for c in cols
            if any(t in c.lower() for t in terms)
        ]
        joins = [
            c for c in cols
            if any(t in c.lower() for t in join_terms)
        ]

        if candidates:
            rows.append({
                "file": str(p),
                "join_columns": " | ".join(joins),
                "candidate_project_mix_columns": " | ".join(candidates),
            })

out = pd.DataFrame(rows).sort_values("file")
pd.set_option("display.max_colwidth", 240)
pd.set_option("display.width", 300)

print(out.to_string(index=False))

dest = Path("reports/phase5m/phase5m_project_mix_schema_preflight.csv")
dest.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(dest, index=False)
print(f"\nWrote: {dest}")
print(f"Files with candidate project-mix fields: {len(out)}")
