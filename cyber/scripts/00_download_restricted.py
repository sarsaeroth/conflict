"""Cyber step 00: fetch the dispute data that may not be republished here.

The Correlates of War project lets anyone download its data but asks users "not to distribute
the dataset to any third party without written permission". Its Militarized Interstate Disputes files
are therefore not in the repository, nor is data/processed/cross_domain_events.csv, which copies rows
from them (step 08 rebuilds it). This step fetches them and checks each against the checksum of
the copy the analysis used. Files already in place are left alone.

By running it you accept the Correlates of War terms: https://correlatesofwar.org/data-sets/

Writes into data/raw/mid/ (see SOURCE.txt there).
"""
from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
COW = "https://correlatesofwar.org/wp-content/uploads/"
# file here, address, path inside the download, SHA-256
FILES = [
    (f"mid/{name} 5.0.csv", COW + "MID-5-Data-and-Supporting-Materials.zip", [f"{name} 5.0.csv"], digest) for name, digest in (
        ("MIDB", "5189071e3b8aa32e1338f3df43fe574f4a0f2a06b2f481a3213c9e8f01211722"),
        ("MIDI", "fc7d5ca720d1fcb94b3b575bbd43f24b4d2552d01e3e950027fee5b0b6bc0381"),
        ("MIDIP", "9350d1b71c24ab2a996549b9adefa11a844a526c32fd91b532a6ec964ecac0cb"))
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
