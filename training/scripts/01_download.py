"""Training step 01: fetch the US training panel of Joyce, McLauchlin and Seymour (2024) from Harvard Dataverse (CC0) and check it against the copy this analysis used."""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "train_the_world"
FILES = {"traintheworld.tab": (10534264, "2da19835aebe6e2025b58f9c3b8db3e3deea40271bbd14803199b2b72e8d9f3e"),
         "isq_replication.do": (10534263, "44ea6c1c6a5815ea96d82134b2d509fb799ae88b438522f78d1cec72b3a19610")}


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (file_id, want) in FILES.items():
        path = RAW / name
        if not path.exists():
            url = f"https://dataverse.harvard.edu/api/access/datafile/{file_id}?format=original"
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=180) as r:
                path.write_bytes(r.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != want:
            raise SystemExit(f"{name}: differs from the copy this analysis used")
        print(name, "matches")


if __name__ == "__main__":
    main()
