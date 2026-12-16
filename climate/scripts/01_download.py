"""Climate step 01: download every source file. All open to anyone; all git-ignored, mostly for size (terms in each SOURCE.txt).

A file already in place is left alone. Every file must match data/raw/checksums.csv, which records the copies the analysis used.
FAOSTAT, the World Bank and V-Dem replace their files as they update, so a fresh download may fail that check: the results then
need a re-run on the newer data, and the checksum line has to be replaced on purpose.
Run with --record to add checksums for files not listed yet.
"""
from __future__ import annotations

import csv
import hashlib
import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SUMS = RAW / "checksums.csv"
CRU = "https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.10/cruts.2604091129.v4.10/"
ZEN = "https://zenodo.org/api/records/5062513/files/"
DV = "https://dataverse.harvard.edu/api/access/datafile/"
FAO = "https://bulks-faostat.fao.org/production/"
SCAD = "https://www.strausscenter.org/wp-content/uploads/"
WB = "https://api.worldbank.org/v2/en/indicator/{}?downloadformat=csv"

# Harvard Dataverse file ids of GAEZ+ 2015 harvested area
GAEZ = {
    "Barley": (3857727, 3862275), "Maize": (3857700, 3862276), "Millet": (3857718, 3862266),
    "Rice": (3857731, 3862264), "Sorghum": (3857702, 3862262), "Wheat": (3857733, 3862258),
}
FILES = {f"cru/cru_ts4.10.1901.2025.{v}.dat.nc.gz": f"{CRU}{v}/cru_ts4.10.1901.2025.{v}.dat.nc.gz" for v in ("pre", "tmp")}
FILES |= {f"calendar/{c}_rf.nc4": f"{ZEN}{c}_rf_ggcmi_crop_calendar_phase3_v1.01.nc4/content" for c in ("bar", "mai", "mil", "ri1", "sor", "swh", "wwh")}
for crop, (rainfed, total) in GAEZ.items():
    FILES[f"gaez/{crop}_Rainfed.tif"] = f"{DV}{rainfed}"
    FILES[f"gaez/{crop}_Total.tif"] = f"{DV}{total}"
FILES |= {
    "borders/ne_50m_admin_0_countries.zip": "https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_countries.zip",
    "faostat/crops.zip": FAO + "Production_Crops_Livestock_E_All_Data_(Normalized).zip",
    "faostat/consumer_prices.zip": FAO + "ConsumerPriceIndices_E_All_Data_(Normalized).zip",
    "vdem/vdem.RData": "https://raw.githubusercontent.com/vdeminstitute/vdemdata/master/data/vdem.RData",
    "protest/mass_mobilization.tab": DV + "4291456",
    "scad/SCAD2018Africa_Final.csv.zip": SCAD + "SCAD2018Africa_Final.csv.zip",
    "scad/SCAD2018LatinAmerica_Final.csv.zip": SCAD + "SCAD2018LatinAmerica_Final.csv.zip",
}
# farming share of GDP, farming share of jobs, population, food share of imports, irrigated share of farmland, income per head
FILES |= {f"worldbank/{i}.zip": WB.format(i) for i in (
    "NV.AGR.TOTL.ZS", "SL.AGR.EMPL.ZS", "SP.POP.TOTL", "TM.VAL.FOOD.ZS.UN", "AG.LND.IRIG.AG.ZS", "NY.GDP.PCAP.KD")}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    known = {r["file"]: r["sha256"] for r in csv.DictReader(SUMS.open())} if SUMS.exists() else {}
    bad = []
    for name, url in FILES.items():
        path = RAW / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            part = path.with_name(path.name + ".part")
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=300) as r, part.open("wb") as f:
                while block := r.read(1 << 20):
                    f.write(block)
            part.rename(path)
        got = sha(path)
        if name not in known and "--record" in sys.argv:
            known[name] = got
        ok = known.get(name) == got
        if not ok:
            bad.append(name)
        print(f"{name}: {path.stat().st_size:,} bytes, {'checksum matches' if ok else 'CHECKSUM DIFFERS OR IS NOT RECORDED'}", flush=True)
    if "--record" in sys.argv:
        with SUMS.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["file", "sha256"])
            w.writerows(sorted(known.items()))
    if bad:
        raise SystemExit(f"{len(bad)} file(s) differ from the copies this analysis used: {', '.join(bad)}")


if __name__ == "__main__":
    main()
