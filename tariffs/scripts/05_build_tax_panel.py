"""Build the monthly panel of prices and tax changes (design in conflict-zdj.14.2).

One row per country, class of goods and month, 2005-09 to 2020-03 (the tests use 2006-01 to 2019-12; the
margin holds the leads and lags). `s` is the change in the log price index minus the change in the log index
at constant tax rates: the tax change of that month as it would show in prices if passed on fully at once.
The classes and their survey kinds were fixed before any price change was looked at: do not change them.
"""
import gzip
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "eurostat"
OUT = ROOT / "data" / "processed"

CLASSES = {"CP031": ("clothing", "I_BCLOT"), "CP032": ("footwear", "I_BCLOT"),
           "CP091": ("audio-visual, photographic and information equipment", "I_BEEQU"),
           "CP051": ("furniture and carpets", "I_BFURN"), "CP052": ("household textiles", "I_BFURN"),
           "CP053": ("household appliances", "I_BFURN"), "CP054": ("glassware and tableware", "I_BFURN"),
           "CP055": ("tools for house and garden", "I_BFURN"),
           "CP095": ("newspapers, books and stationery", "I_BBOOK"), "CP011": ("food", "I_BFOOD")}
FIRST, LAST = "2005-09", "2020-03"


def monthly(table):
    """Monthly index (2015=100) by country and class, wide: months in rows."""
    rows = {}
    with gzip.open(RAW / f"{table}.tsv.gz", "rt", encoding="utf8") as f:
        head = f.readline().rstrip("\n").split("\t")
        months = [m.strip() for m in head[1:]]
        for line in f:
            parts = line.rstrip("\n").split("\t")
            _, unit, coicop, geo = parts[0].split(",")
            if unit != "I15" or coicop not in CLASSES or len(geo) != 2 or geo in ("EA", "EU"):
                continue
            rows[(geo, coicop)] = [np.nan if v.strip().startswith(":") else float(v.split()[0]) for v in parts[1:]]
    d = pd.DataFrame(rows, index=pd.PeriodIndex(months, freq="M")).sort_index()
    return d.sort_index(axis=1)


def yearly(table, wanted, extra):
    """Yearly series by country: {(code, country): series over years}."""
    rows = {}
    with gzip.open(RAW / f"{table}.tsv.gz", "rt", encoding="utf8") as f:
        head = f.readline().rstrip("\n").split("\t")
        years = [int(y.strip()) for y in head[1:]]
        dims = head[0].split("\\")[0].split(",")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            k = dict(zip(dims, parts[0].split(",")))
            if len(k["geo"]) != 2 or any(k[a] != b for a, b in extra.items()):
                continue
            code = k.get("indic_is", k.get("na_item"))
            if code in wanted:
                rows[(code, k["geo"])] = [np.nan if v.strip().startswith(":") else float(v.split()[0]) for v in parts[1:]]
    return pd.DataFrame(rows, index=years).sort_index()


def year_before(series, year):
    """Value of the year before; if missing, the nearest earlier year within two more."""
    for back in (1, 2, 3):
        v = series.get(year - back, np.nan)
        if not np.isnan(v):
            return v
    return np.nan


def main():
    price, const = monthly("prc_hicp_midx"), monthly("prc_hicp_cind")
    both = price.columns.intersection(const.columns)
    dlp = np.log(price[both]).diff()
    s = dlp - np.log(const[both]).diff()
    long = pd.concat([dlp.loc[FIRST:LAST].stack([0, 1], future_stack=True).rename("dlp"),
                      s.loc[FIRST:LAST].stack([0, 1], future_stack=True).rename("s")], axis=1).reset_index()
    long.columns = ["month", "country", "coicop", "dlp", "s"]
    long = long.dropna(subset=["dlp", "s"])
    long["class_name"] = long.coicop.map(lambda c: CLASSES[c][0])
    long["kind"] = long.coicop.map(lambda c: CLASSES[c][1])
    long["year"] = long.month.dt.year

    people = {"unit": "PC_IND", "ind_type": "IND_TOTAL"}
    buy = yearly("isoc_ec_ibuy", set(k for _, k in CLASSES.values()) | {"I_BLT12"}, people)
    look = yearly("isoc_ci_ac_i", {"I_IUIF"}, people)
    gdp = yearly("nama_10_gdp", {"B1GQ"}, {"unit": "CLV_PCH_PRE"})

    def lookup(frame, code, country, year, lagged=True):
        if (code, country) not in frame.columns:
            return np.nan
        col = frame[(code, country)]
        return year_before(col, year) if lagged else col.get(year, np.nan)

    keys = long[["country", "kind", "year"]].drop_duplicates()
    keys["buy_kind"] = [lookup(buy, k, c, y) for c, k, y in zip(keys.country, keys.kind, keys.year)]
    cy = long[["country", "year"]].drop_duplicates()
    cy["buy_any"] = [lookup(buy, "I_BLT12", c, y) for c, y in zip(cy.country, cy.year)]
    cy["look"] = [lookup(look, "I_IUIF", c, y) for c, y in zip(cy.country, cy.year)]
    cy["growth"] = [lookup(gdp, "B1GQ", c, y, lagged=False) for c, y in zip(cy.country, cy.year)]
    long = long.merge(keys, on=["country", "kind", "year"]).merge(cy, on=["country", "year"])
    long = long.sort_values(["country", "coicop", "month"])
    OUT.mkdir(parents=True, exist_ok=True)
    long.to_csv(OUT / "tax_panel.csv", index=False, float_format="%.6g")

    # looking-up and buying by country and year, for the test on price levels
    use = pd.concat([look["I_IUIF"].stack().rename("look"), buy["I_BLT12"].stack().rename("buy_any")], axis=1).reset_index()
    use.columns = ["year", "country", "look", "buy_any"]
    use = use[use.year.between(2002, 2019)].sort_values(["country", "year"])
    use.to_csv(OUT / "online_use.csv", index=False, float_format="%.6g")

    ev = long[(long.s.abs() >= 0.005) & long.month.between("2006-01", "2019-12")].assign(direction=lambda d: np.where(d.s > 0, "increase", "decrease"))
    by = ev.groupby(["country", "month", "direction"]).agg(classes=("coicop", "size"), median_size=("s", "median")).reset_index()
    by["broad"] = by.classes >= 5
    by.to_csv(ROOT / "artifacts" / "tax_changes.csv", index=False, float_format="%.4g")
    print(len(long), "rows;", long.country.nunique(), "countries;", len(by), "tax changes,",
          int((by.direction == "increase").sum()), "increases,", int(by.broad.sum()), "broad")


if __name__ == "__main__":
    main()
