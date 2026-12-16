"""Drafting step 01: who states send instead of their own citizens. Foreign recruits and commercial military actors, all CC0.

A file already in place is left alone; every file must match data/raw/checksums.csv. Run with --record to list new files.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SUMS = RAW / "checksums.csv"
API = "https://dataverse.harvard.edu/api/"
SETS = {  # folder: (doi, files wanted; none = all)
    "legionnaires": ("10.7910/DVN/U8GLNS", None),
    "dictators_legions": ("10.7910/DVN/1SQ044", None),
    "cmad": ("10.7910/DVN/TOFZ09", None),
    "buying_survival": ("10.7910/DVN/RDRPC0", {"ReadMe.md", "data_final_pi.csv", "full_data.csv", "mercs_new_vars.tab", "cases.tab", "PSD_V4_1990-2007_csv.tab",
                                                "PSED_1990_2012Feb_2019.csv", "ucdp-prio-acd-221.xlsx", "Data_Cleaning.R", "Main_Analysis.R", "merging.R", "psed.R"}),
}


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=300) as r:
        return r.read()


def main() -> None:
    known = {r["file"]: r["sha256"] for r in csv.DictReader(SUMS.open())} if SUMS.exists() else {}
    bad = []
    for folder, (doi, wanted) in SETS.items():
        (RAW / folder).mkdir(parents=True, exist_ok=True)
        files = json.loads(get(f"{API}datasets/:persistentId/?persistentId=doi:{doi}"))["data"]["latestVersion"]["files"]
        for f in files:
            if wanted is not None and f["label"] not in wanted:
                continue
            name = f"{folder}/{f['label'].replace(' ', '_').replace('/', '_')}"
            path = RAW / name
            if not path.exists():
                path.write_bytes(get(f"{API}access/datafile/{f['dataFile']['id']}"))
            got = hashlib.sha256(path.read_bytes()).hexdigest()
            if name not in known and "--record" in sys.argv:
                known[name] = got
            if known.get(name) != got:
                bad.append(name)
            print(f"{name}: {path.stat().st_size:,} bytes, {'checksum matches' if known.get(name) == got else 'CHECKSUM DIFFERS OR IS NOT RECORDED'}")
    name = "vdem/vdem.RData"  # V-Dem v16, CC BY-SA 4.0; ignored for size
    path = RAW / name
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        path.write_bytes(get("https://raw.githubusercontent.com/vdeminstitute/vdemdata/master/data/vdem.RData"))
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if name not in known and "--record" in sys.argv:
        known[name] = got
    if known.get(name) != got:
        bad.append(name)
    if "--record" in sys.argv:
        with SUMS.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["file", "sha256"])
            w.writerows(sorted(known.items()))
    if bad:
        raise SystemExit(f"{len(bad)} file(s) differ from the copies this analysis used: {', '.join(bad)}")


if __name__ == "__main__":
    main()
