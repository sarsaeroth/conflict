"""Drafting step 21: what is known about the countries foreign recruits might come from, before the recruit counts are joined.

Downloads the UN migrant table (CC BY 3.0 IGO) and two World Bank series (CC BY 4.0) into data/raw/origins/ (git-ignored, checksummed; run with --record to list new files)
and writes data/processed/origin_predictors.csv, one row per country. Every measure is from before February 2022. Also reads CEPII gravity and UN voting from trade/, UCDP events from
markets/ and the Maddison table from economy/. This step never opens the recruit counts.
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pyreadr

ROOT = Path(__file__).resolve().parents[1]
REPO, RAW, OUT = ROOT.parent, ROOT / "data" / "raw" / "origins", ROOT / "data" / "processed"
SUMS = ROOT / "data" / "raw" / "checksums.csv"
WB = "https://api.worldbank.org/v2/country/all/indicator/{}?format=json&date=2012:2021&per_page=5000"
FILES = {
    "un_migrants_2024.xlsx": "https://www.un.org/development/desa/pd/sites/www.un.org.development.desa.pd/files/undesa_pd_2024_ims_stock_by_sex_destination_and_origin.xlsx",
    "wb_countries.json": "https://api.worldbank.org/v2/country?format=json&per_page=400",
    "wb_population.json": WB.format("SP.POP.TOTL"),
    "wb_income.json": WB.format("NY.GDP.PCAP.PP.KD"),
}
SOVIET = "ARM AZE BLR EST GEO KAZ KGZ LTU LVA MDA TJK TKM UZB".split()


def fetch() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    known = pd.read_csv(SUMS).set_index("file").sha256.to_dict()
    for name, url in FILES.items():
        p = RAW / name
        if not p.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
            p.write_bytes(urllib.request.urlopen(req, timeout=180).read())
        key, got = f"origins/{name}", hashlib.sha256(p.read_bytes()).hexdigest()
        if key not in known and "--record" in sys.argv:
            known[key] = got
        elif known.get(key) != got:
            sys.exit(f"{key}: checksum differs from the one recorded (the source may have been revised)")
    if "--record" in sys.argv:
        pd.Series(known, name="sha256").rename_axis("file").sort_index().to_csv(SUMS)


def wb(name: str) -> pd.Series:
    d = [(r["countryiso3code"], int(r["date"]), r["value"]) for r in json.loads((RAW / name).read_text())[1] if r["value"] is not None]
    return pd.DataFrame(d, columns=["iso3", "year", "v"]).sort_values("year").groupby("iso3").v.last()


def main() -> None:
    fetch()
    c = pd.DataFrame([(r["id"], r["name"], r["region"]["value"].strip(), r["latitude"], r["longitude"]) for r in json.loads((RAW / "wb_countries.json").read_text())[1]
                      if r["region"]["value"].strip() != "Aggregates"], columns=["iso3", "country", "region", "lat", "lon"]).set_index("iso3")
    c[["lat", "lon"]] = c[["lat", "lon"]].apply(pd.to_numeric)
    c.loc["TWN"] = ["Taiwan", "East Asia & Pacific", 25.03, 121.57]
    c.loc["PSE", ["lat", "lon"]], c.loc["ISR", ["lat", "lon"]] = (31.9, 35.2), (31.78, 35.22)

    g = list(pyreadr.read_r(str(REPO / "trade/data/raw/cepii_gravity/unpacked/Gravity_V202211.rds")).values())[0]
    g = g[(g.iso3_d == "RUS") & (g.year == 2021) & (g.country_exists_o == 1)].drop_duplicates("iso3_o").set_index("iso3_o")
    c["population"] = wb("wb_population.json").reindex(c.index).fillna(g.pop_o * 1000)
    c["distance_km"] = g.dist.reindex(c.index)

    m = pd.read_excel(REPO / "economy/data/raw/mpd2023.xlsx", sheet_name="Full data")
    m = m[m.year.between(2012, 2021) & m.gdppc.notna()].sort_values("year").groupby("countrycode").gdppc.last()
    w = wb("wb_income.json")
    ratio = float(np.exp(np.log(m / w).median()))
    c["income"] = w.reindex(c.index)
    c["income_source"] = np.where(c.income.notna(), "World Bank", np.where(c.index.isin(m.index), "Maddison", ""))
    c["income"] = c.income.fillna(m.reindex(c.index) / ratio)
    print(f"Maddison income is {ratio:.3f} of the World Bank's at the median; used for", c.index[c.income_source.eq("Maddison")].tolist())

    s = openpyxl.load_workbook(RAW / "un_migrants_2024.xlsx", read_only=True)["Table 1"]
    rows = [(r[6], r[13]) for r in s.iter_rows(values_only=True) if r[4] == 643 and isinstance(r[6], int) and r[6] < 900]
    num = {int(v): k for k, v in g.iso3num_o.items()}
    un = pd.DataFrame(rows, columns=["m49", "n"])
    un["iso3"] = un.m49.map(num)
    print("UN origins without a code:", un[un.iso3.isna()].values.tolist(), "| listed:", len(un), "| smallest:", un.n.min())
    c["migrants_2020"] = un.dropna().set_index("iso3").n.reindex(c.index)

    v = pd.read_csv(REPO / "trade/data/raw/unga_voting/IdealpointestimatesFP_2026FP.csv", usecols=["ccode", "iso3c", "IdealPointFP", "year"])
    v21 = v[v.year.between(2017, 2021)].groupby("iso3c").IdealPointFP.mean()
    c["votes_like_russia"] = -(v21 - v21["RUS"]).abs().reindex(c.index)

    z = zipfile.ZipFile(REPO / "markets/data/raw/ucdp/ged261-csv.zip")
    e = pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(".csv"))), usecols=["year", "country_id", "best"], low_memory=False)
    d = e[e.year.between(2012, 2021)].groupby("country_id").best.sum()
    code = v[v.year.eq(2021)].set_index("ccode").iso3c.to_dict() | {678: "YEM", 260: "DEU", 345: "SRB", 340: "SRB", 713: "TWN", 347: "XKX", 6662: "PSE", 666: "ISR"}
    lost = d[[k for k in d.index if k not in code]]
    print("UCDP codes not matched:", lost.to_dict())
    c["war_deaths"] = d.groupby(code).sum().reindex(c.index).fillna(0)

    c["visa_free"] = c.index.isin(pd.read_csv(ROOT / "data/raw/handcoded_foreigners/visa_free.csv").iso3).astype(int)
    c["soviet"] = c.index.isin(SOVIET).astype(int)
    c = c.drop(index=["RUS", "UKR"])
    c.sort_index().round(4).to_csv(OUT / "origin_predictors.csv")
    big = c[c.population > 250_000]
    print(len(c), "countries;", len(big), "over 250,000 people; missing among these:")
    print({k: big.index[big[k].isna()].tolist() for k in ("distance_km", "income", "votes_like_russia", "lat")}, "migrants listed for", int(c.migrants_2020.notna().sum()))


if __name__ == "__main__":
    main()
