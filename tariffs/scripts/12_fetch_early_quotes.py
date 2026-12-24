"""Fetch the UK statistics office's price quotes for 1988 to 1995 (release 007392, Open Government Licence v3.0).

Only the files that hold October to December are fetched: the yearly files for 1988 to 1994 and the fourth quarter of 1995
(about 860 MB; not tracked in git for size, kept by checksum). Quotes from February 1996 to 2009 are not openly served.
"""
import csv
import hashlib
import sys
import time
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "ons_early"
BASE = ("https://www.ons.gov.uk/file?uri=/economy/inflationandpriceindices/adhocs/"
        "007392consumerpriceinflationpricequotes1988to1996/")
FILES = [f"researchquotes{y}allquarters.zip" for y in range(1988, 1995)] + ["researchquotes1995q4.zip"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / "checksums.csv"
    sums = {}
    if path.exists():
        with open(path) as f:
            sums = {r["file"]: r["sha256"] for r in csv.DictReader(f)}
    for name in FILES:
        p = RAW / name
        if p.exists() and sums.get(name) == sha(p):
            continue
        if p.exists() and name in sums:
            sys.exit(f"{p} does not match its recorded checksum")
        req = urllib.request.Request(BASE + name, headers={"User-Agent": "research-script"})
        with urllib.request.urlopen(req, timeout=1800) as r, open(p, "wb") as out:
            while block := r.read(1 << 20):
                out.write(block)
        sums[name] = sha(p)
        print("fetched", name, p.stat().st_size, flush=True)
        with open(path, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["file", "sha256"])
            for k in sorted(sums):
                w.writerow([k, sums[k]])
        time.sleep(5)


if __name__ == "__main__":
    main()
