"""Build the regional price tables for the UK and Poland (design in conflict-zdj.14.3).

UK: the statistics office's price quotes for October to December, 2010 to 2019, cut down to one row per item,
region, year and kind of shop: number of quotes and the mean and spread of the log price. Poland: the mean price
for October to December by item, voivodship and year. Groups of items were fixed before any price was looked at.
"""
import io, json, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
YEARS = range(2010, 2020)
MONTHS = (10, 11, 12)

# UK: classes of the statistics office's own list of items (division, group, class as DDGGCC)
UK_HEAVY = {30102, 30103, 30200, 50101, 50102, 50200, 50301, 50400, 50500, 90101, 90102, 90103, 90104, 90501, 90502, 90503}
UK_SERVICES = {30104, 40302, 50303, 50602, 70203, 90105, 90401, 90402, 110101, 110102, 120101}
UK_REGIONS = {2: ("UKI", "London"), 3: ("UKJ", "South East"), 4: ("UKK", "South West"), 5: ("UKH", "East of England"),
              6: ("UKF", "East Midlands"), 7: ("UKG", "West Midlands"), 8: ("UKE", "Yorkshire and the Humber"),
              9: ("UKD", "North West"), 10: ("UKC", "North East"), 11: ("UKL", "Wales"), 12: ("UKM", "Scotland"),
              13: ("UKN", "Northern Ireland")}
VALID = (3, 4)      # quotes used in the index: validated, and validated after a query

# Poland: items of the Local Data Bank's table of monthly retail prices, by the start of their name
PL_HEAVY = ["men's suit, ", "men's shirt", "men's cotton undershirt", "women's tights", "trousers (aged 6-11)", "men's low leather shoes",
            "women's low leather shoes", "synthetic net curtain", "frotté cotton towel", "food mixer", "microwave oven",
            "porcelain soup plate", "DVD player", "personal MP3 player", "portable MP4 media player", "sink fixture",
            "local daily newspaper", "regional newspaper"]
PL_SERVICES = ["men's suit dry-cleaning", "resoling men's shoes", "consultation of a specialist doctor", "single ticket for intra-urban bus",
               "taxi daily fare", "cinema ticket", "men's hair-cutting"]
PL_LEFT_OUT = ["beer", "cigarettes", "cold water", "heating of dwellings", "hard coal", "hot water", "unleaded 95", "disel oil",
               "refuse collection", "segregated waste", "non-segregated waste", "washing powder", "toilet soap", "tooth-paste"]


def uk_group(code):
    if code in UK_HEAVY:
        return "heavy"
    if code in UK_SERVICES:
        return "services"
    if code // 100 in (101, 102):
        return "comparison"
    return None


def uk_files():
    """Yield (name, open file) for every quotes file that can hold October to December."""
    ons = RAW / "ons"
    for y in range(2010, 2015):
        with zipfile.ZipFile(ons / f"pricequote{y}.zip") as z:
            name = next(n for n in z.namelist() if "q4" in n.lower())
            yield name, z.open(name)
    for name in ["upload-pricequote2015q4.csv", "upload-pricequote2016q4.csv", "upload-pricequotes201812.csv",
                 "upload-pricequotes201910.csv", "upload-pricequotes201911.csv", "upload-pricequotes201912v1.csv"]:
        yield name, open(ons / name, "rb")
    with zipfile.ZipFile(ons / "pricequote201703to201711.zip") as z:
        for m in ("201710", "201711"):
            with zipfile.ZipFile(io.BytesIO(z.read(f"price_quote_{m}.zip"))) as inner:
                yield inner.namelist()[0], inner.open(inner.namelist()[0])
    for name in ["pricequote201712.zip", "pricequote201810.zip", "pricequote201811.zip"]:
        with zipfile.ZipFile(ons / name) as z:
            yield z.namelist()[0], z.open(z.namelist()[0])


def uk_classes():
    """Item to class, from the office's lists of 2016 to 2019 (they carry items back to 1996)."""
    ons = RAW / "ons"
    frames = [pd.read_csv(ons / f"upload-cpiclassificationframework{y}.csv", encoding="latin-1") for y in (2019, 2018)]
    for y in (2017, 2016):
        with zipfile.ZipFile(ons / f"cpiclassificationframework{y}.zip") as z:
            frames.append(pd.read_csv(z.open(z.namelist()[0]), encoding="latin-1"))
    for f in frames:
        f.columns = [c.strip().lower() for c in f.columns]
    c = pd.concat(frames).drop_duplicates("item_id")
    return dict(zip(c.item_id, c.coicop4_id))


def uk():
    classes = uk_classes()
    parts, names, dropped = [], {}, {"no class": 0}
    for name, f in uk_files():
        d = pd.read_csv(f, encoding="latin-1", low_memory=False)
        f.close()
        d.columns = [c.strip().upper() for c in d.columns]
        d = d[(d.QUOTE_DATE % 100).isin(MONTHS) & d.VALIDITY.isin(VALID) & d.REGION.isin(UK_REGIONS) & (d.PRICE > 0)]
        if "ITEM_DESC" in d:
            names.update(dict(zip(d.ITEM_ID, d.ITEM_DESC.astype(str).str.strip())))
        d = d.assign(coicop=d.ITEM_ID.map(classes))
        dropped["no class"] += int(d.coicop.isna().sum())
        d = d.assign(group=d.coicop.map(lambda c: uk_group(int(c)) if pd.notna(c) else None)).dropna(subset=["group"])
        d = d.assign(year=d.QUOTE_DATE // 100, lp=np.log(d.PRICE), sale=d.INDICATOR_BOX.astype(str).str.strip().eq("S"),
                     chain=np.where(d.SHOP_TYPE == 1, "chain", np.where(d.SHOP_TYPE == 2, "independent", "other")))
        parts.append(d[["year", "QUOTE_DATE", "ITEM_ID", "coicop", "group", "REGION", "SHOP_CODE", "chain", "lp", "sale"]])
        print(name, len(d), flush=True)
    q = pd.concat(parts, ignore_index=True)
    q["region"] = q.REGION.map(lambda r: UK_REGIONS[r][0])
    # one price per shop, item and year first (mean over the months seen), so a shop counts once
    shop = q.groupby(["year", "ITEM_ID", "coicop", "group", "region", "chain", "SHOP_CODE"]).agg(lp=("lp", "mean"), sale=("sale", "mean")).reset_index()

    def cells(d, by):
        return d.groupby(by).agg(shops=("lp", "size"), mean_lp=("lp", "mean"), sd_lp=("lp", "std"), sale_share=("sale", "mean")).reset_index()

    base = ["year", "ITEM_ID", "coicop", "group", "region"]
    allshops = cells(shop, base).assign(shops_kind="all")
    bykind = cells(shop[shop.chain != "other"], base + ["chain"]).rename(columns={"chain": "shops_kind"})
    keys = ["year", "ITEM_ID", "coicop", "group", "region", "chain", "SHOP_CODE"]
    nosale = cells(q[~q.sale].groupby(keys).agg(lp=("lp", "mean"), sale=("sale", "mean")).reset_index(), base).assign(shops_kind="all, no sale quotes")
    # placebo: the same shops with region labels shuffled inside each item and year, so only sampling noise is left
    rng = np.random.default_rng(2026)
    mixed = shop.sort_values(keys).reset_index(drop=True)
    mixed["region"] = mixed.groupby(["year", "ITEM_ID"]).region.transform(lambda r: rng.permutation(r.to_numpy()))
    placebo = cells(mixed, base).assign(shops_kind="all, regions shuffled")
    out = pd.concat([allshops, bykind, nosale, placebo], ignore_index=True).rename(columns={"ITEM_ID": "item"})
    out["item_name"] = out.item.map(names)
    out.to_csv(OUT / "uk_region_items.csv", index=False, float_format="%.6g")
    print("UK:", len(out), "rows;", out.item.nunique(), "items; quotes without a class:", dropped["no class"])


def pl_group(name):
    if any(name.startswith(s) for s in PL_LEFT_OUT):
        return None
    if any(name.startswith(s) for s in PL_SERVICES):
        return "services"
    if any(name.startswith(s) for s in PL_HEAVY):
        return "heavy"
    return "comparison"


def poland():
    folder = RAW / "poland"
    rows = []
    for v in json.loads((folder / "variables.json").read_text()):
        p = folder / f"prices_{v['id']}.json"
        if not p.exists():
            continue
        g = pl_group(v["n2"])
        for unit in json.loads(p.read_text()).get("results", []):
            for val in unit["values"]:
                if val.get("val") not in (None, 0) and int(val["year"]) in YEARS:
                    rows.append({"item": v["n2"], "group": g, "month": v["n1"], "region": unit["name"].strip().title(),
                                 "region_id": unit["id"], "year": int(val["year"]), "price": float(val["val"])})
    d = pd.DataFrame(rows)
    d = d[d.group.notna()]
    d["lp"] = np.log(d.price)
    out = d.groupby(["year", "item", "group", "region", "region_id"]).agg(months=("lp", "size"), mean_lp=("lp", "mean")).reset_index()
    out.to_csv(OUT / "pl_region_items.csv", index=False, float_format="%.6g")
    print("Poland:", len(out), "rows;", out.item.nunique(), "items;", out.region.nunique(), "regions")


def exposure():
    """Online buying and daily internet use by UK region and year (Eurostat), and income per head by region."""
    import gzip
    rows = []
    for table, code, col in [("isoc_r_blt12_i", "I_BLT12", "buy"), ("isoc_r_iuse_i", "I_IDAY", "daily_use")]:
        with gzip.open(RAW / "eurostat" / f"{table}.tsv.gz", "rt", encoding="utf8") as f:
            head = f.readline().rstrip("\n").split("\t")
            dims = head[0].split("\\")[0].split(",")
            years = [int(y.strip()) for y in head[1:]]
            for line in f:
                parts = line.rstrip("\n").split("\t")
                k = dict(zip(dims, parts[0].split(",")))
                if k["indic_is"] == code and k["unit"] == "PC_IND" and re.fullmatch(r"UK[C-N]", k["geo"]):
                    for y, v in zip(years, parts[1:]):
                        if not v.strip().startswith(":"):
                            rows.append({"region": k["geo"], "year": y, "measure": col, "value": float(v.split()[0])})
    # disposable household income per head, pounds, by region (the office's ITL 1 codes are TLC to TLN)
    import openpyxl
    wb = openpyxl.load_workbook(RAW / "ons" / "regionalgrossdisposablehouseholdincomeallitlregions2024.xlsx", read_only=True)
    table = list(wb["Table 3"].iter_rows(values_only=True))
    head = next(i for i, r in enumerate(table) if r[0] == "ITL")
    cols = table[head]
    for r in table[head + 1:]:
        if r[0] == "ITL1" and re.fullmatch(r"TL[C-N]", str(r[1])):
            for c, v in zip(cols[3:], r[3:]):
                if v is not None and 2006 <= int(c) <= 2020:
                    rows.append({"region": "UK" + r[1][2], "year": int(c), "measure": "income", "value": float(v)})
    e = pd.DataFrame(rows).pivot_table(index=["region", "year"], columns="measure", values="value").reset_index()
    # a missing survey year is filled from the years on either side, inside the region
    e = e.sort_values(["region", "year"])
    e["buy_filled"] = e.groupby("region").buy.transform(lambda v: v.interpolate(limit_area="inside"))
    e.to_csv(OUT / "uk_region_online.csv", index=False, float_format="%.6g")
    print("UK online use:", len(e), "region-years")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    uk()
    exposure()
    if (RAW / "poland" / "variables.json").exists():
        poland()


if __name__ == "__main__":
    main()
