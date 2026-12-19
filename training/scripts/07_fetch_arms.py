"""Training step 07: fetch four tables from SIPRI's Arms Transfers Database through the site's public download (no account): deliveries by recipient and year, 1950-2024,
for all suppliers, the United States, the Soviet Union and Russia, and China. SIPRI's terms forbid reproducing the data, so the files are git-ignored.

A file already on disk is kept: the database is revised yearly, and a new fetch would change the results.
"""
from __future__ import annotations

import base64
import json
import time
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "sipri_arms"
BASE = "https://atbackend.sipri.org/api/p"
SUPPLIERS = {"all": [], "us": [1150764], "russia": [1150650, 1150759], "china": [1150841]}  # the site's own ids; Russia includes the Soviet Union


def table(suppliers: list[int]) -> bytes:
    f = [{"field": "Year range 1", "oldField": "", "condition": "contains", "value1": 1950, "value2": 2024, "listData": []}]
    if suppliers:
        f.append({"field": "Supplier", "oldField": "", "condition": "contains", "value1": "", "value2": "", "listData": suppliers})
    f += [{"field": "DeliveryType", "oldField": "", "condition": "", "value1": "delivered", "value2": "", "listData": []},
          {"field": "Status", "oldField": "", "condition": "", "value1": "0", "value2": "", "listData": []}]
    q = urllib.request.Request(BASE + "/trades/import-export-csv/", data=json.dumps({"filters": f, "logic": "AND"}).encode(), headers={"User-Agent": "research-script", "Content-Type": "application/json"})
    with urllib.request.urlopen(q, timeout=300) as r:
        return base64.b64decode(json.load(r)["bytes"])


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, ids in SUPPLIERS.items():
        path = RAW / f"deliveries_{name}.csv"
        if not path.exists():
            path.write_bytes(table(ids))
            time.sleep(10)
        print(name, len(path.read_bytes()), "bytes")


if __name__ == "__main__":
    main()
