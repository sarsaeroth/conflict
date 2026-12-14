"""P2 step 1: load and normalize the three raw sources.

- COW National Material Capabilities v6.0 (state-year, 1816-2016)
- COW Inter-State War Data v4.0 (war-participant, 1823-2003)
- Maddison Project Database 2023 (GDP per capita and population)

Writes economy/data/processed/{nmc,wars,gdp}.csv keyed on COW ccode.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

# Maddison country name -> COW state name, where the two differ.
MADDISON_TO_COW_NAME = {
    "United States": "United States of America",
    "Bolivia (Plurinational State of)": "Bolivia",
    "D.R. of the Congo": "Democratic Republic of the Congo",
    "U.R. of Tanzania: Mainland": "Tanzania",
    "Iran (Islamic Republic of)": "Iran",
    "Syrian Arab Republic": "Syria",
    "Taiwan, Province of China": "Taiwan",
    "D.P.R. of Korea": "North Korea",
    "Republic of Korea": "South Korea",
    "Lao People's DR": "Laos",
    "Viet Nam": "Vietnam",
    "Former Yugoslavia": "Yugoslavia",
    "Venezuela (Bolivarian Republic of)": "Venezuela",
    "Republic of Moldova": "Moldova",
    "TFYR of Macedonia": "Macedonia",
    "Côte d'Ivoire": "Ivory Coast",
    "Cabo Verde": "Cape Verde",
    "Sudan (Former)": "Sudan",
}
RUSSIA_CCODE = 365  # COW treats Russia/USSR as one state; Maddison splits it.


def load_nmc() -> pd.DataFrame:
    df = pd.read_csv(RAW / "NMC-60-abridged.csv")
    comps = ["milex", "milper", "irst", "pec", "tpop", "upop", "cinc"]
    df[comps] = df[comps].where(df[comps] != -9)
    return df.drop(columns=["version"])


def load_wars() -> pd.DataFrame:
    df = pd.read_csv(RAW / "Inter-StateWarData_v4.0.csv")
    df.columns = [c.strip() for c in df.columns]
    out = pd.DataFrame({
        "war_num": df["WarNum"],
        "war_name": df["WarName"].str.strip(),
        "ccode": df["ccode"],
        "state": df["StateName"].str.strip(),
        "side": df["Side"],
        "start_year": df["StartYear1"],
        "end_year": df[["EndYear1", "EndYear2"]].max(axis=1),
        "initiator": df["Initiator"] == 1,
        "outcome_code": df["Outcome"],
        "bat_death": df["BatDeath"].where(df["BatDeath"] >= 0),
    })
    out["outcome"] = out["outcome_code"].map({1: "win", 2: "lose"}).fillna("other")
    return out


def load_gdp() -> pd.DataFrame:
    m = pd.read_excel(RAW / "mpd2023.xlsx", sheet_name="Full data")
    m = m[m["year"] >= 1800].copy()
    codes = pd.read_csv(RAW / "COW-country-codes.csv").drop_duplicates("CCode")
    name_to_ccode = dict(zip(codes["StateNme"], codes["CCode"]))
    m["cow_name"] = m["country"].map(lambda c: MADDISON_TO_COW_NAME.get(c, c))
    m["ccode"] = m["cow_name"].map(name_to_ccode)
    ussr = (m["country"] == "Former USSR") & (m["year"] <= 1991)
    rus = (m["country"] == "Russian Federation") & (m["year"] > 1991)
    m.loc[ussr | rus, "ccode"] = RUSSIA_CCODE
    m.loc[(m["country"] == "Russian Federation") & (m["year"] <= 1991), "ccode"] = np.nan
    m = m.dropna(subset=["ccode"]).copy()
    m["ccode"] = m["ccode"].astype(int)
    m["gdp"] = m["gdppc"] * m["pop"] / 1000.0  # millions of 2011 international dollars
    return m[["ccode", "year", "gdppc", "pop", "gdp"]].sort_values(["ccode", "year"])


def main() -> None:
    nmc, wars, gdp = load_nmc(), load_wars(), load_gdp()
    nmc.to_csv(PROC / "nmc.csv", index=False)
    wars.to_csv(PROC / "wars.csv", index=False)
    gdp.to_csv(PROC / "gdp.csv", index=False)
    print(f"NMC:   {len(nmc)} state-years, {nmc.ccode.nunique()} states, {nmc.year.min()}-{nmc.year.max()}")
    print(f"Wars:  {len(wars)} participant rows, {wars.war_num.nunique()} wars, "
          f"{wars.start_year.min()}-{wars.end_year.max()}")
    print(wars["outcome"].value_counts().to_string())
    print(f"GDP:   {len(gdp)} state-years with a COW code, {gdp.ccode.nunique()} states")
    part = wars[["ccode", "start_year"]].merge(
        gdp.dropna(subset=["gdp"]), left_on=["ccode", "start_year"], right_on=["ccode", "year"], how="left")
    print(f"War participants with GDP in the start year: {part.gdp.notna().sum()} of {len(part)}")


if __name__ == "__main__":
    main()
