"""Markets step 26: download government bond prices for the lending powers step 24 lacks.

Yale's Investor's Monthly Manual database (London, 1869-1929) and Hall, Payne and Sargent's prices of US federal debt (1776 on).
Neither may be passed on, so both are git-ignored (terms in data/raw/bonds_more/SOURCE.txt). A file already in place is left alone;
either way it must match the checksum of the copy the analysis used.
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "bonds_more"
US = "https://raw.githubusercontent.com/jepayne/US-Federal-Debt-Public/master/Industrial-Suite/DataFrames/"
FILES = {
    "yale_imm.zip": ("https://som.yale.edu/sites/default/files/2021-12/Totaldata.zip", "8d8a1fc43800924be18bb2031a93a6a17475fc071aa5389a0216713e5155a2d6"),
    "us_BondPrice.csv": (US + "BondPrice.csv", "d01381876a8a2d0063c2b483c3f51f83247b8e6040cfba7204b1b92a3d94e229"),
    "us_BondList.csv": (US + "BondList.csv", "958ea8321e9811839e14ddf226b1264cfacb734383e2f97e1febb630d625148a"),
}


def main() -> None:
    for name, (url, sha) in FILES.items():
        path = OUT / name
        if not path.exists():
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=600) as r:
                path.write_bytes(r.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise SystemExit(f"{name}: differs from the copy this analysis used")
        print(f"{name}: {path.stat().st_size:,} bytes, checksum matches")


if __name__ == "__main__":
    main()
