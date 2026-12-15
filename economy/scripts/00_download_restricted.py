"""War economy step 00: fetch the source files that may not be republished here.

The Correlates of War project lets anyone download its data but asks users "not to distribute
the dataset to any third party without written permission". The Major-Protege dataset is offered on an
author's page with no licence stated. Neither is in the repository, nor are the tables that
copy their rows (data/processed/ except gdp.csv). This step fetches them from their publishers and
checks each against the checksum of the copy the analysis used. Files already in place are left alone.

By running it you accept the Correlates of War terms: https://correlatesofwar.org/data-sets/

Writes into data/raw/ (see SOURCE_restricted.txt there).
"""
from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
COW = "https://correlatesofwar.org/wp-content/uploads/"
# file here, address, path inside the download (a zip inside a zip is written with two entries), SHA-256
FILES = [
    ("Inter-StateWarData_v4.0.csv", COW + "Inter-StateWarData_v4.0.csv", [], "2535e30b145141c331a07d12d91e498ad8bdd3db32ba8d3bd88c4fda54817731"),
    ("COW-country-codes.csv", COW + "COW-country-codes.csv", [], "9b66dad6b9c0db83bc3c15c501b033164348bd8bd82aa14974067684c4d28bc5"),
    ("NMC-70-abridged.csv", COW + "NMCv7.zip", ["NMCv7/NMC-v7-abridged.zip", "NMC-70-abridged.csv"], "807a7092ea50b5957c7280d591dac5db16e572f6158fda0fa6c306bc27d8bf7a"),
    ("alliances/alliance_v4.1_by_directed_yearly.csv", COW + "version4.1_csv.zip", ["version4.1_csv/alliance_v4.1_by_directed_yearly.csv"],
     "23360b71dfcb3c5d38f6d572ad18bd3bd85c37ee0f7891e6c057d126a6b4d5d9"),
    ("protege/Major_Protege_Dataset_v1.1.csv", "https://www.marknieman.net/materials/Major%20Protege%20Dataset%20v1.1.csv", [],
     "946127beecace6925779ec1627dbc1654011fcf77ac3ce2048fd317a5e64554b"),
]


def main() -> None:
    for name, url, inside, digest in FILES:
        path = RAW / name
        if path.exists():
            print(f"{name}: already here")
            continue
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=300) as r:
            data = r.read()
        for member in inside:
            data = zipfile.ZipFile(io.BytesIO(data)).read(member)
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"{name}: differs from the copy this analysis used; the publisher may have issued a new version")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        print(f"{name}: {len(data):,} bytes")


if __name__ == "__main__":
    main()
