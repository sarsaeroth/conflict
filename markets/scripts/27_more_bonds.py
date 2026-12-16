"""Markets step 27: five more wars for the question in step 25, with bonds of the lending powers.

Step 25's source holds only debt issued in foreign currency, so Britain and the United States are missing and France and Germany are thin.
Yale's London prices (1869-1929) and Hall, Payne and Sargent's US prices fill a country in a war where step 25 has no price for it in the four
months before. That completes five wars: Mexican-American (1846), Egypt (1882), Sino-French (1884), Spanish-American (1898), First World War.

Rules, fixed before any new price move was looked at: step 25's source stays first choice; long central-government debt only (no exchequer or
treasury bills, annuities, police or guaranteed loans); price = late in the month, else the mean of high and low, else the opening; neutral
countries are still taken from step 25's source; the tests are step 25's. The five new wars are shown alone, then all 27 together, then
without the two world wars, because London was then a belligerent's market in which German and Austrian debt could not be paid.

Reads data/raw/bonds/, data/raw/bonds_more/ and economy/data/processed/. Writes artifacts/bond_tests_27.csv and
bond_wars_27.csv (git-ignored: it copies Correlates of War's winners by war).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART, RAW = ROOT / "artifacts", ROOT / "data" / "raw" / "bonds_more"
spec = importlib.util.spec_from_file_location("step25", Path(__file__).with_name("25_bonds_and_winners.py"))
step25 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step25)

LONG_DEBT = {
    "United Kingdom": r"^United Kingdom .*(?:Consols|New Stock|Reduced Loan)",
    "United States of America": r"^United States ",
    "France": r"^France (?!.*Treasury)",
    "Germany": r"^(?:German Imperial|Prussia|North German)",
    "Austria": r"^Austria (?!.*(?:Treasury|Certificates|Guaranteed))",
}
WORLD_WARS = {"World War I", "World War II"}


def yale() -> pd.DataFrame:
    prices = ["PriceMonthOpen", "PriceMonthHigh", "PriceMonthLow", "PriceMonthLate"]
    y = pd.read_csv(RAW / "yale_imm.zip", low_memory=False, encoding="latin-1")
    y = y[y["Type"] == "Government Bond"].copy()
    y[prices] = y[prices].apply(pd.to_numeric, errors="coerce")
    y["px"] = y["PriceMonthLate"].fillna((y["PriceMonthHigh"] + y["PriceMonthLow"]) / 2).fillna(y["PriceMonthOpen"])
    y = y[y["px"] > 0]
    y["t"] = (y["Year"] * 12 + y["Month"]).astype(int)
    # the first rate in the name is the one paid, unless the name says it was cut and the cut has happened
    first = pd.to_numeric(y["Name"].str.extract(r"(\d+(?:\.\d+)?) ?%")[0])
    cut = y["Name"].str.extract(r"(?:[Rr]educed to|then) (\d+(?:\.\d+)?)%")[0].astype(float)
    when = y["Name"].str.extract(r"(?:until|in) (1\d{3})")[0].astype(float)
    y["coupon"] = first.where(~(cut.notna() & (y["Year"] > when)), cut)
    y["bond_ID"] = "yale " + y["NewID"].astype(str)
    return y.drop_duplicates(["bond_ID", "t"])


def more_bonds(y: pd.DataFrame) -> pd.DataFrame:
    out = [y[y["Name"].str.contains(pattern, na=False)].assign(country=country) for country, pattern in LONG_DEBT.items()]
    p = pd.read_csv(RAW / "us_BondPrice.csv", low_memory=False)
    p = p[p["Series"] == "Average"].drop(columns="Series").melt("L1 ID", var_name="month", value_name="px")
    p["px"] = pd.to_numeric(p["px"], errors="coerce")
    p = p[(p["px"] > 0) & (p["month"] < "1869")]
    kind = pd.read_csv(RAW / "us_BondList.csv", low_memory=False).drop_duplicates("L1 ID").set_index("L1 ID")
    p["coupon"] = pd.to_numeric(p["L1 ID"].map(kind["Coupon Rate"]), errors="coerce")
    p = p[p["L1 ID"].map(kind["Treasury's Name Of Issue"]).str.startswith("Loan of", na=False)]
    p["t"] = p["month"].str[:4].astype(int) * 12 + p["month"].str[5:7].astype(int)
    out.append(p.assign(country="United States of America", bond_ID="us " + p["L1 ID"].astype(str)))
    return pd.concat(out)[["country", "bond_ID", "t", "px", "coupon"]]


def agreement(b: pd.DataFrame, y: pd.DataFrame) -> dict:
    """Twelve-month changes in a country's median bond, step 25's source against Yale's, where both have the country."""
    def yearly(x: pd.DataFrame) -> pd.DataFrame:
        later = x[["bond_ID", "t", "px"]].assign(t=lambda d: d["t"] - 12)
        z = x.merge(later, on=["bond_ID", "t"], suffixes=("", "_later"))
        z["change"] = np.log(z["px_later"] / z["px"])
        return z.groupby(["country", "t"])["change"].median()
    names = sorted(set(b["country"]))
    y = y.assign(country=y["Name"].str.extract(f"^({'|'.join(names)}) ")[0]).dropna(subset=["country"])
    both = pd.concat([yearly(b), yearly(y)], axis=1, keys=["a", "b"]).dropna()
    return {"test": "check: twelve-month changes, step 25's source against Yale's, rank correlation over country-months", "wars": np.nan, "right": len(both), "estimate": both.corr("spearman").iloc[0, 1]}


def main() -> None:
    rng = np.random.default_rng(2026)
    b, w = step25.load()
    y = yale()
    old, _ = step25.build(b, w)
    wars, sides = step25.build(b, w, more_bonds(y))
    wars["new"] = ~wars["war_num"].isin(old["war_num"])
    share, mean = step25.share, step25.mean

    rows = [agreement(b, y)]
    for note, x in (("5 new wars", wars[wars["new"]]), ("all 27 wars", wars), ("without the world wars", wars[~wars["war"].isin(WORLD_WARS)]),
                    ("without repudiated Soviet debt", wars[~wars["war"].isin(step25.REPUDIATED)])):
        rows += [share(f"1 lower yield before the war wins, {note}", x["yield lead"]), share(f"2 better bonds at the outbreak wins, {note}", x["outbreak"]), mean(f"2 winner's average lead at the outbreak, {note}", x["outbreak"], rng),
                 share(f"3 better bonds wins, last months of the war, {note}", x["last months of the war"]), mean(f"3 winner's average lead, last months of the war, {note}", x["last months of the war"], rng),
                 mean(f"3 growth of the winner's lead from the outbreak to the last months, {note}", x["learned"], rng)]
    for p in ("outbreak", "last months of the war", "after the end"):
        for note, z in (("all wars", sides), ("without the world wars", sides[~sides["war"].isin(WORLD_WARS)]), ("without disowned debt", sides[~sides["disowned"]]), ("two or more bonds a side", sides[sides["bonds"] >= 2])):
            rows.append(step25.against_neutrals(f"4 winners minus losers against neutral countries, {p}, {note}", z, p, rng))
    for name in ("GDP", "military spending", "overall capability"):
        rows.append(share(f"5 larger {name} wins, same wars", wars[name]))
    z = wars[wars["military spending"].notna() & wars["outbreak"].notna()]
    for label, col in (("larger military spending", "military spending"), ("lower yield before the war", "yield lead"), ("better bonds at the outbreak", "outbreak")):
        rows.append(share(f"5 {label} wins, wars with all three known", z[col]))
    t = pd.DataFrame(rows)
    t.to_csv(ART / "bond_tests_27.csv", index=False)
    wars.to_csv(ART / "bond_wars_27.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 110)
    print(wars.loc[wars["new"], ["war", "start", "months", "winner", "loser", "yield_winner", "yield_loser", *step25.POINTS]].round(3).to_string(index=False), "\n")
    print(t.round(4).to_string(index=False))
    print("""
Caveats
- Coverage: 27 wars, so a market has to be right 20 times to stand out. Yale's file is cut off at an Excel sheet's row limit. The Franco-Prussian
  war is still missing: no Prussian bond was priced in London before it began.
- Coding: the added bonds pay in the borrower's own currency or gold, and step 25's in sterling or dollars, so yields are less alike than price
  changes. For Egypt and the First World War, London was the market of a belligerent, and enemy debt could not be paid there.
- Unobservable: as in step 25, a bond prices the chance of being paid, not of winning.""")


if __name__ == "__main__":
    main()
