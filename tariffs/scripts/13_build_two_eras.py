"""One price per seller, item and year for two eras of UK price quotes: 1988-1995 and 2010-2019 (October to December).

Writes data/processed/uk_sellers.parquet (not tracked: 20 MB, rebuilt here) and uk_income_two_eras.csv.
Reading the eight early spreadsheets takes about fifteen minutes. Design in conflict-zdj.14.6.
"""
import importlib.util
import io
import re
import zipfile
from pathlib import Path
import numpy as np
import openpyxl
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("regions", HERE / "09_build_regions.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
EARLY = range(1988, 1996)
KEEP = ["quote_date", "item_id", "validity", "shop_code", "price", "region", "shop_type"]


def late():
    classes = R.uk_classes()
    parts = []
    for name, f in R.uk_files():
        d = pd.read_csv(f, encoding="latin-1", low_memory=False)
        f.close()
        d.columns = [c.strip().lower() for c in d.columns]
        d = d[(d.quote_date % 100).isin(R.MONTHS) & d.validity.isin(R.VALID) & d.region.isin(R.UK_REGIONS) & (d.price > 0)]
        d = d.assign(coicop=d.item_id.map(classes)).dropna(subset=["coicop"])
        d = d.assign(group=d.coicop.map(lambda c: R.uk_group(int(c)))).dropna(subset=["group"])
        parts.append(d[KEEP + ["group"]])
    return pd.concat(parts, ignore_index=True)


def early():
    parts = []
    for p in sorted((R.RAW / "ons_early").glob("*.zip")):
        with zipfile.ZipFile(p) as z:
            wb = openpyxl.load_workbook(io.BytesIO(z.read(z.namelist()[0])), read_only=True)
        for ws in wb.worksheets:
            if not ws.title.lower().endswith("q4"):
                continue
            rows = ws.iter_rows(values_only=True)
            head = [str(x).strip() for x in next(rows)]
            idx = [head.index(k) for k in KEEP]
            d = pd.DataFrame([[r[i] for i in idx] for r in rows], columns=KEEP)
            d["region"] = pd.to_numeric(d.region, errors="coerce")      # a missing region is written "."
            d = d.dropna(subset=["region", "price"]).astype({"region": int, "quote_date": int, "item_id": int, "validity": int})
            d = d[(d.quote_date % 100).isin(R.MONTHS) & d.validity.isin(R.VALID) & d.region.isin(R.UK_REGIONS) & (d.price > 0)]
            parts.append(d)
            print(p.name, len(d), flush=True)
    return pd.concat(parts, ignore_index=True)


def kinds(e, l):
    """An early item's kind: that of the same item id in 2010-19, else that of its first four digits if they agree."""
    direct = l.groupby("item_id").group.first()
    prefix = direct.groupby(direct.index // 100).agg(lambda s: s.iloc[0] if s.nunique() == 1 else None)
    items = pd.Series(sorted(e.item_id.unique()))
    g = items.map(direct).fillna((items // 100).map(prefix))
    how = np.where(items.isin(direct.index), "same item", np.where(g.notna(), "first four digits", "left out"))
    table = pd.DataFrame({"item": items, "group": g, "how": how})
    return table


def income():
    wb = openpyxl.load_workbook(R.RAW / "ons" / "regionalgrossdisposablehouseholdincomeallitlregions2024.xlsx", read_only=True)
    table = list(wb["Table 3"].iter_rows(values_only=True))
    head = next(i for i, r in enumerate(table) if r[0] == "ITL")
    rows = []
    for r in table[head + 1:]:
        if r[0] == "ITL1" and re.fullmatch(r"TL[C-N]", str(r[1])):
            v = dict(zip([int(c) for c in table[head][3:]], r[3:]))
            rows.append({"region": "UK" + r[1][2], "income_1997_99": np.mean([v[y] for y in (1997, 1998, 1999)]),
                         "income_2010_19": np.mean([v[y] for y in range(2010, 2020)])})
    pd.DataFrame(rows).to_csv(R.OUT / "uk_income_two_eras.csv", index=False, float_format="%.6g")


def main():
    l, e = late(), early()
    k = kinds(e, l)
    k.to_csv(R.OUT / "uk_early_item_kinds.csv", index=False)
    print(k.groupby(["how", "group"], dropna=False).size().to_string())
    e = e.merge(k[["item", "group"]].rename(columns={"item": "item_id"}), on="item_id").dropna(subset=["group"])
    q = pd.concat([l.assign(era="2010-2019"), e.assign(era="1988-1995")], ignore_index=True)
    q["year"] = q.quote_date // 100
    q["lp"] = np.log(q.price.astype(float))
    q["region"] = q.region.map(lambda r: R.UK_REGIONS[r][0])
    q["chain"] = q.shop_type.astype(int) == 1
    s = q.groupby(["era", "year", "item_id", "group", "region", "shop_code"]).agg(lp=("lp", "mean"), chain=("chain", "max")).reset_index()
    s = s.rename(columns={"item_id": "item", "shop_code": "seller"}).sort_values(["year", "item", "region", "seller"]).reset_index(drop=True)
    s.to_parquet(R.OUT / "uk_sellers.parquet", index=False)
    income()
    print(s.groupby(["era", "group"]).size().to_string())


if __name__ == "__main__":
    main()
