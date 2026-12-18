"""Training step 02: one table of provider, country and year: US trainees (1999-2018), the support each of three powers signals (1950-2012), and each country's UN voting distance
from, and trade share with, that power.

Reads trade/data/processed/influence_panel.csv (trade step 02) and economy/data/raw/protege/ (McManus and Nieman's Major Protege Dataset). The output copies the support score, so it is git-ignored.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
OUT = ROOT / "data" / "processed"
POWERS = {"us": ("United States", 2), "china": ("China", 710), "russia": ("Russia", 365)}


def codes() -> dict[int, str]:
    v = pd.read_csv(REPO / "trade/data/raw/unga_voting/IdealpointestimatesFP_2026FP.csv", usecols=["ccode", "iso3c", "year"])
    return v.sort_values("year").groupby("ccode").iso3c.last().to_dict() | {678: "YEM", 260: "DEU", 345: "SRB", 713: "TWN", 347: "XKX"}


def population() -> pd.DataFrame:
    folder = REPO / "trade/data/raw/wdi/SP.POP.TOTL"
    f = next(p for p in sorted(folder.glob("*.csv")) if p.name.startswith("API_"))
    w = pd.read_csv(f, skiprows=4).rename(columns={"Country Code": "iso3"})
    w = w.melt(id_vars="iso3", value_vars=[c for c in w if c.isdigit()], var_name="year", value_name="population")
    return w.assign(year=w.year.astype(int)).dropna()


def main() -> None:
    iso = codes()
    p = pd.read_csv(REPO / "trade/data/processed/influence_panel.csv").merge(population(), on=["iso3", "year"], how="left")
    s = pd.read_csv(REPO / "economy/data/raw/protege/Major_Protege_Dataset_v1.1.csv", usecols=["major_power", "ccode2", "year", "median"])
    s["iso3"] = s.ccode2.map(iso)
    t = pd.read_stata(ROOT / "data/raw/train_the_world/traintheworld.tab")
    t = t[t.year.ge(1999) & t.NATOAndOthers.eq(0) & t.regforce.eq(1) & t.iraqaf.eq(0)].dropna(subset=["log_trainees"])
    t["iso3"] = t.ccode.astype(int).map(iso)
    print("training rows without a country code:", int(t.iso3.isna().sum()), "; support rows:", int(s.iso3.isna().sum()))
    parts = []
    for key, (name, _) in POWERS.items():
        d = p[["iso3", "year", "region", "gdp_usd", "population", f"vote_distance_{key}", f"trade_share_{key}"]].copy()
        d.columns = ["iso3", "year", "region", "gdp_usd", "population", "vote_distance", "trade_share"]
        d["provider"] = key
        d = d.merge(s[s.major_power.eq(name)][["iso3", "year", "median"]].rename(columns={"median": "support"}), on=["iso3", "year"], how="left")
        if key == "us":
            d = d.merge(t[["iso3", "year", "log_trainees", "log_trainexp"]], on=["iso3", "year"], how="left")
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d["log_gdp"], d["log_population"] = np.log(d.gdp_usd), np.log(d.population)
    d = d[d.year.between(1950, 2025)].drop(columns=["gdp_usd", "population"])
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "provider_panel.csv", index=False)
    print(d.groupby("provider")[["support", "log_trainees", "vote_distance", "trade_share", "log_gdp", "log_population"]].count())


if __name__ == "__main__":
    main()
