"""Build the country x category x year panel of price levels and online buying (design in conflict-zdj.14)."""
import gzip, io
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "eurostat"
OUT = ROOT / "data" / "processed"

HEAVY = {"A010301": "clothing", "A010302": "footwear", "A010901": "audio-visual and information equipment",
         "A010503": "household appliances", "A010501": "furniture"}
COMPARISON = {"A01010101": "bread and cereals", "A01010102": "meat", "A01010103": "fish", "A01010104": "milk, cheese and eggs",
              "A01010105": "oils and fats", "A01010106": "fruits, vegetables, potatoes", "A01010199": "other food",
              "A010102": "non-alcoholic beverages"}
SERVICES = {"A0111": "restaurants and hotels", "A010703": "transport services", "A0104": "housing, water and energy"}
CARS = {"A010701": "personal transport equipment"}
KIND = {"A010301": "I_BCLOT", "A010302": "I_BCLOT", "A010901": "I_BEEQU", "A010503": "I_BFURN", "A010501": "I_BFURN"}
KIND.update({c: "I_BFOOD" for c in COMPARISON})
COUNTRIES = ["AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "EL", "HU", "IE", "IT", "LV", "LT", "LU", "MT",
             "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE", "UK", "NO", "IS", "CH"]
YEARS = list(range(1995, 2020))


def read(name):
    """Eurostat TSV to long form: one row per series and year, flags dropped, ':' as missing."""
    with gzip.open(RAW / f"{name}.tsv.gz", "rt", encoding="utf8") as f:
        df = pd.read_csv(f, sep="\t", dtype=str)
    key = df.columns[0]
    dims = key.split("\\")[0].split(",")
    parts = df[key].str.split(",", expand=True)
    parts.columns = dims
    vals = df.drop(columns=key)
    vals.columns = [c.strip() for c in vals.columns]
    long = pd.concat([parts, vals], axis=1).melt(id_vars=dims, var_name="year", value_name="v")
    long["v"] = pd.to_numeric(long["v"].str.extract(r"(-?[\d.]+)")[0], errors="coerce")
    long["year"] = long["year"].astype(int)
    return long.dropna(subset=["v"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = read("prc_ppp_ind")
    cats = {**HEAVY, **COMPARISON, **SERVICES, **CARS}
    pli = p[(p.na_item == "PLI_EU27_2020") & p.ppp_cat.isin(cats) & p.geo.isin(COUNTRIES) & p.year.isin(YEARS)]
    pli = pli.rename(columns={"geo": "country", "ppp_cat": "category", "v": "pli"})[["country", "category", "year", "pli"]]
    pli["name"] = pli.category.map(cats)
    pli["group"] = np.select([pli.category.isin(HEAVY), pli.category.isin(COMPARISON), pli.category.isin(SERVICES)],
                             ["heavy", "comparison", "services"], "cars")
    old = p[(p.na_item == "PLI_EU15") & p.ppp_cat.isin(cats) & p.geo.isin(COUNTRIES) & p.year.isin(YEARS)]
    old = old.rename(columns={"geo": "country", "ppp_cat": "category", "v": "pli_eu15"})[["country", "category", "year", "pli_eu15"]]
    pli = pli.merge(old, on=["country", "category", "year"], how="outer")
    pli["name"] = pli.category.map(cats)
    pli["group"] = np.select([pli.category.isin(HEAVY), pli.category.isin(COMPARISON), pli.category.isin(SERVICES)],
                             ["heavy", "comparison", "services"], "cars")
    inc = p[(p.na_item == "EXP_EUR_HAB") & (p.ppp_cat == "A01") & p.geo.isin(COUNTRIES) & p.year.isin(YEARS)]
    inc = inc.rename(columns={"geo": "country", "v": "income_eur"})[["country", "year", "income_eur"]]

    b = read("isoc_ec_ibuy")
    b = b[(b.ind_type == "IND_TOTAL") & (b.unit == "PC_IND") & b.geo.isin(COUNTRIES) & b.year.between(2004, 2019)]
    wide = b.pivot_table(index=["geo", "year"], columns="indic_is", values="v").reset_index().rename(columns={"geo": "country"})
    keep = ["country", "year"] + [c for c in ["I_BLT12", "I_BCLOT", "I_BEEQU", "I_BFURN", "I_BFOOD", "I_BFEU", "I_BFWRLD", "I_BFDOM"] if c in wide]
    buy = wide[keep]

    panel = pli.merge(inc, on=["country", "year"], how="left").merge(buy, on=["country", "year"], how="left")
    panel["kind_code"] = panel.category.map(KIND)
    panel["takeup"] = np.nan
    for code in sorted(set(KIND.values())):
        m = panel.kind_code == code
        panel.loc[m, "takeup"] = panel.loc[m, code]
    # the rule set beforehand: both series in at least 10 of the 16 years 2004-2019
    main_rows = panel[panel.group.isin(["heavy", "comparison"]) & panel.year.between(2004, 2019)]
    ok = (main_rows.dropna(subset=["pli", "takeup"]).groupby("country").year.nunique() >= 10)
    kept = sorted(ok[ok].index)
    print("countries kept:", len(kept), "dropped:", sorted(set(COUNTRIES) - set(kept)))
    panel = panel[panel.country.isin(kept)].sort_values(["country", "category", "year"])
    panel.to_csv(OUT / "price_panel.csv", index=False, float_format="%.6g")
    cov = (panel[panel.year >= 2004].groupby("year")
           .agg(countries_price=("country", "nunique"), rows=("pli", "size"),
                takeup_rows=("takeup", lambda s: int(s.notna().sum())),
                eu_seller_rows=("I_BFEU", lambda s: int(s.notna().sum())),
                world_seller_rows=("I_BFWRLD", lambda s: int(s.notna().sum()))).reset_index())
    cov.to_csv(ROOT / "artifacts" / "coverage_by_year.csv", index=False)
    print(cov.to_string(index=False))
    print("price years:", panel.year.min(), panel.year.max(), "| categories:", panel.category.nunique())
    print(panel.groupby("group").category.nunique().to_string())


if __name__ == "__main__":
    main()
