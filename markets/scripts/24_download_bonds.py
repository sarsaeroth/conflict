"""Markets step 24: download two centuries of sovereign bond prices (Meyer, Reinhart and Trebesch 2022, CC0).

A file already in place is left alone; either way it must match the checksum of the copy the analysis used.
Writes data/raw/bonds/returns_prices.tab (git-ignored for size).
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "bonds" / "returns_prices.tab"
URL = "https://dataverse.harvard.edu/api/access/datafile/5742275"
SHA256 = "e84a6654803723c94d36613ee6fba3bad6f651f01647dbe78fdbe269bc50fd4a"


def main() -> None:
    if not OUT.exists():
        with urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "research-script"}), timeout=600) as r:
            OUT.write_bytes(r.read())
    if hashlib.sha256(OUT.read_bytes()).hexdigest() != SHA256:
        raise SystemExit(f"{OUT.name}: differs from the copy this analysis used")
    print(f"{OUT.name}: {OUT.stat().st_size:,} bytes, checksum matches")


if __name__ == "__main__":
    main()
