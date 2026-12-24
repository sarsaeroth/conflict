"""Fetch the files for the regional price test (design in conflict-zdj.14.3).

UK: the Office for National Statistics' price quotes for October to December of 2010 to 2019 (Open Government
Licence v3.0; ignored for size, kept by checksum) and its lists of items by class. Poland: monthly retail prices
by voivodship from Statistics Poland's Local Data Bank (CC BY 4.0; its open interface allows 100 calls in 15
minutes without a key, so this step pauses between calls). Eurostat: online buying and internet use by region.
Files already on disk with the recorded checksum are kept.
"""
import csv, hashlib, json, sys, time, urllib.error, urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
ONS = ("https://www.ons.gov.uk/file?uri=/economy/inflationandpriceindices/datasets/"
       "consumerpriceindicescpiandretailpricesindexrpiitemindicesandpricequotes/")
ONS_FILES = ["pricequotes2010/pricequote2010.zip", "pricequotes2011/pricequote2011.zip", "pricequotes2012/pricequote2012.zip",
             "pricesquote2013/pricequote2013.zip", "pricequotes2014/pricequote2014.zip",
             "pricequotequarter42015/upload-pricequote2015q4.csv", "pricequotesquarter42016/upload-pricequote2016q4.csv",
             "pricequotes2017/pricequote201703to201711.zip", "pricequotesdecember2017/pricequote201712.zip",
             "pricequoteoctober2018/pricequote201810.zip", "pricequotenovember2018/pricequote201811.zip",
             "pricequotesdecember2018/upload-pricequotes201812.csv", "pricequotesoctober2019/upload-pricequotes201910.csv",
             "pricequotesnovember2019/upload-pricequotes201911.csv", "pricequotesdecember2019/upload-pricequotes201912v1.csv",
             "2016classificationframework/cpiclassificationframework2016.zip",
             "cpi2017classificationframework/cpiclassificationframework2017.zip",
             "cpi2018classificationframework/upload-cpiclassificationframework2018.csv",
             "cpi2019classificationframework/upload-cpiclassificationframework2019.csv"]
GDHI = ("https://www.ons.gov.uk/file?uri=/economy/regionalaccounts/grossdisposablehouseholdincome/datasets/"
        "regionalgrossdisposablehouseholdincomegdhi/1997to2024/regionalgrossdisposablehouseholdincomeallitlregions2024.xlsx")
EUROSTAT = "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/{}?format=TSV&compressed=true"
EUROSTAT_TABLES = ["isoc_r_blt12_i", "isoc_r_iuse_i", "nama_10r_2hhinc"]
BDL = "https://bdl.stat.gov.pl/api/v1/"
MONTHS = ["October", "November", "December"]


def get(url, timeout=600):
    """Fetch a URL. When the server says the call limit is reached (429), wait out its quarter hour and try again."""
    req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 3:
                raise
            wait = int(str(e.headers.get("Retry-After", "960")).split()[0])
            if wait > 20 * 60:       # the twelve-hour allowance is used up: stop, and run this step again later
                sys.exit(f"call limit reached; the server asks for {wait // 60} minutes. Run this step again after that.")
            print("call limit reached; waiting", wait // 60 + 1, "minutes", flush=True)
            time.sleep(wait + 60)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(folder, name, url, sums, pause=2):
    p = folder / name
    if p.exists() and sums.get(name) == sha(p):
        return False
    if p.exists() and name in sums:
        sys.exit(f"{p} does not match its recorded checksum")
    p.write_bytes(get(url))
    sums[name] = sha(p)
    print("fetched", name, p.stat().st_size, flush=True)
    time.sleep(pause)
    return True


def with_sums(folder, work):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "checksums.csv"
    sums = {}
    if path.exists():
        with open(path) as f:
            sums = {r["file"]: r["sha256"] for r in csv.DictReader(f)}
    try:
        work(sums)
    finally:
        with open(path, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["file", "sha256"])
            for k in sorted(sums):
                w.writerow([k, sums[k]])


def poland(folder, sums):
    """The list of price series, then October to December prices for every item, voivodship and year."""
    if "variables.json" not in sums or not (folder / "variables.json").exists():
        rows, page = [], 0
        while True:
            d = json.loads(get(f"{BDL}variables?subject-id=P2917&format=json&lang=en&page-size=100&page={page}"))
            rows += d["results"]
            time.sleep(11)
            if len(rows) >= d["totalRecords"] or not d["results"]:
                break
            page += 1
        (folder / "variables.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0))
        sums["variables.json"] = sha(folder / "variables.json")
    rows = json.loads((folder / "variables.json").read_text())
    wanted = [v for v in rows if v["n1"] in MONTHS and v.get("measureUnitName") == "PLN"]
    for v in wanted:
        name = f"prices_{v['id']}.json"
        if (folder / name).exists() and sums.get(name) == sha(folder / name):
            continue
        fetch(folder, name, f"{BDL}data/by-variable/{v['id']}?unit-level=2&format=json&lang=en&page-size=100", sums, pause=11)


def main():
    with_sums(RAW / "ons", lambda sums: [fetch(RAW / "ons", u.split("/")[-1], ONS + u, sums) for u in ONS_FILES])
    with_sums(RAW / "ons", lambda sums: fetch(RAW / "ons", GDHI.split("/")[-1], GDHI, sums))
    with_sums(RAW / "eurostat", lambda sums: [fetch(RAW / "eurostat", f"{t}.tsv.gz", EUROSTAT.format(t), sums) for t in EUROSTAT_TABLES])
    with_sums(RAW / "poland", lambda sums: poland(RAW / "poland", sums))


if __name__ == "__main__":
    main()
