from pathlib import Path
import requests

URL = "https://raw.githubusercontent.com/fivethirtyeight/data/master/fandango/fandango_score_comparison.csv"
OUT = Path("data/raw/fivethirtyeight_fandango_score_comparison.csv")

def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(URL, timeout=30)
    response.raise_for_status()
    OUT.write_bytes(response.content)
    print(f"Wrote {OUT} ({OUT.stat().st_size:,} bytes)")

if __name__ == "__main__":
    main()
