"""Fetch the Eurostat tables used in this project (CC BY 4.0, so the files are committed).

Kept if already on disk with the recorded checksum: Eurostat revises its tables, and a fresh
copy would change results. Delete the files and checksums.csv to refresh on purpose.
"""
import csv, gzip, hashlib, sys, time, urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "eurostat"
TABLES = ["prc_ppp_ind", "isoc_ec_ibuy", "isoc_ec_ib20", "isoc_ec_ibos",
          # added for the tax-change test (conflict-zdj.14.2): monthly prices, the same at constant tax rates,
          # internet activities, yearly real growth
          "prc_hicp_midx", "prc_hicp_cind", "isoc_ci_ac_i", "nama_10_gdp"]
# tables fetched in part: the key picks yearly real growth of GDP only
KEYS = {"nama_10_gdp": "/A.CLV_PCH_PRE.B1GQ."}
URL = "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/{}{}?format=TSV&compressed=true"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    sums_path = RAW / "checksums.csv"
    sums = {}
    if sums_path.exists():
        with open(sums_path) as f:
            sums = {r["file"]: r["sha256"] for r in csv.DictReader(f)}
    for t in TABLES:
        p = RAW / f"{t}.tsv.gz"
        if p.exists() and sums.get(p.name) == sha(p):
            print("kept", p.name)
            continue
        if p.exists() and p.name in sums:
            sys.exit(f"{p.name} does not match its recorded checksum")
        req = urllib.request.Request(URL.format(t, KEYS.get(t, "")), headers={"User-Agent": "research-script"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
        gzip.decompress(data)  # fails if the answer is not the table
        p.write_bytes(data)
        sums[p.name] = sha(p)
        print("fetched", p.name, len(data))
        time.sleep(2)
    with open(sums_path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file", "sha256"])
        for k in sorted(sums):
            w.writerow([k, sums[k]])


if __name__ == "__main__":
    main()
