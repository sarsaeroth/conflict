"""Training step 12: fetch US troops abroad and exercises with the US from the troopdata package's repository (GPL-3; pinned to one commit, checksummed)."""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "us_presence"
BASE = "https://raw.githubusercontent.com/meflynn/troopdata/972d0c7f0799f134a9a7ed5925e7055082b40c1e/data-raw/"
FILES = {"troopdata-rebuild-country-year.csv": "875aa5c712506950786d791feb2a01b030c61e9afbc6df37baee5f453ce5fe5e",
         "mme_v7.csv": "e6356ed4b8569133841723ad4bc6fe436b49b28570dd721940d61edb771d8719"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, want in FILES.items():
        path = OUT / name
        if not path.exists():
            with urllib.request.urlopen(urllib.request.Request(BASE + name, headers={"User-Agent": "research-script"}), timeout=300) as r:
                path.write_bytes(r.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != want:
            raise SystemExit(f"{name}: checksum differs from the copy the results were made with")
        print("ok", name)


if __name__ == "__main__":
    main()
