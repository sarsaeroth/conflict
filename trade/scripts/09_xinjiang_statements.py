"""Trade step 09: who signs for China at the UN, and does economic presence predict it?

Outcome: each state's position on three rival joint statements about Xinjiang at the UN
(July 2019, October 2019, October 2020): signed the statement supporting China, signed the
one criticising it, or neither. Transcribed from the table in Wikipedia's "International
reactions to the persecution of Uyghurs in China" (data/raw/published_xinjiang_hk_statements/;
CC BY-SA), the only open source found for the pro-China side. The table's fourth column
(March 2021) is left out: its source notes say it matches no single statement.

`score` runs from -3 (criticised China all three times) to +3 (supported it all three).

Predictors, all dated 2017 or earlier (before the first statement):
- Chinese loans and grants committed 2000-2017 as a share of 2017 GDP (AidData; capped at
  the 99th percentile, see step 03);
- China's share of the state's goods trade in 2017;
- UN General Assembly voting lean toward China (against the United States) in 2017: how
  aligned the state already was;
- a US security tie (hand list, step 04) and log GDP per head.

Tests: OLS of the score on standardised predictors (robust errors), with and without the
prior voting lean; logits for 'ever supported' and 'ever criticised'. The question is
whether money and trade add anything once prior alignment is known.

Writes artifacts/xinjiang_data.csv and xinjiang_tests.csv.
"""
from __future__ import annotations

import importlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "artifacts"
MONTHS = ["2019-07", "2019-10", "2020-10"]
MANUAL = {"Russia": "RUS", "Iran": "IRN", "Syria": "SYR", "Vietnam": "VNM", "Laos": "LAO", "North Korea": "PRK", "South Korea": "KOR", "Venezuela": "VEN", "Bolivia": "BOL",
          "Tanzania": "TZA", "Moldova": "MDA", "Brunei": "BRN", "Czech Republic": "CZE", "Czechia": "CZE", "Turkey": "TUR", "Ivory Coast": "CIV", "Cape Verde": "CPV",
          "East Timor": "TLS", "Eswatini": "SWZ", "The Gambia": "GMB", "Gambia": "GMB", "The Bahamas": "BHS", "Bahamas": "BHS", "Democratic Republic of the Congo": "COD",
          "Republic of the Congo": "COG", "Micronesia": "FSM", "Federated States of Micronesia": "FSM", "North Macedonia": "MKD", "Palestine": "PSE", "State of Palestine": "PSE",
          "São Tomé and Príncipe": "STP", "Kyrgyzstan": "KGZ", "United States": "USA", "United Kingdom": "GBR", "Myanmar": "MMR", "Saint Kitts and Nevis": "KNA",
          "Saint Lucia": "LCA", "Saint Vincent and the Grenadines": "VCT", "Guinea-Bissau": "GNB", "Timor-Leste": "TLS", "Slovakia": "SVK",
          "Brunei Darussalam": "BRN", "Congo": "COG", "Côte d'Ivoire [Ivory Coast]": "CIV", "Eswatini [Swaziland]": "SWZ", "United States of America": "USA"}
FULL = ["china_finance_stock", "trade_share_china", "lean_china", "us_tie", "log_gdp_pc"]


def build() -> pd.DataFrame:
    x = pd.read_csv(RAW / "published_xinjiang_hk_statements" / "wikipedia_xinjiang_positions_2019_2021.csv")
    x = x[x["statement_month"].isin(MONTHS) & (x["position"] != "china")]
    x["v"] = x["position"].map({"support": 1, "condemn": -1, "none": 0})
    s = x.groupby("country").agg(score=("v", "sum"), ever_support=("v", lambda v: int((v == 1).any())), ever_condemn=("v", lambda v: int((v == -1).any()))).reset_index()
    names = pd.read_csv(RAW / "fbic" / "Diplometrics_FBIC-excerpt_1995-2025_20261030.csv", usecols=["countrya", "iso3a"]).drop_duplicates()
    s["iso3"] = s["country"].map({**dict(zip(names["countrya"], names["iso3a"])), **MANUAL})
    unmatched = sorted(s.loc[s["iso3"].isna(), "country"])
    p = pd.read_csv(PROC / "influence_panel.csv")
    cap = p["china_finance_usd"].div(p["gdp_usd"]).quantile(0.99)
    fin = p[p["year"].between(2000, 2017)].assign(f=lambda d: (d["china_finance_usd"] / d["gdp_usd"]).clip(upper=cap)).groupby("iso3")["f"].sum().rename("china_finance_stock")
    p17 = p[p["year"] == 2017][["iso3", "region", "trade_share_china", "lean_china", "gdp_usd"]]
    pop = pd.read_csv(next((RAW / "wdi" / "SP.POP.TOTL").glob("API_*.csv")), skiprows=4)[["Country Code", "2017"]].rename(columns={"Country Code": "iso3", "2017": "pop"})
    d = s.dropna(subset=["iso3"]).merge(p17, on="iso3", how="left").merge(fin, on="iso3", how="left").merge(pop, on="iso3", how="left")
    d["log_gdp_pc"] = np.log(d["gdp_usd"] / d["pop"])
    d["us_tie"] = d["iso3"].isin(importlib.import_module("04_who_restricts_huawei").US_TIE).astype(int)
    d = d[~d["iso3"].isin(["USA", "RUS", "CHN"])]
    d.attrs["unmatched"] = unmatched
    return d.sort_values("iso3").reset_index(drop=True)


def std(m: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    Z = (m[cols] - m[cols].mean()) / m[cols].std()
    if "us_tie" in cols:
        Z["us_tie"] = m["us_tie"]
    return sm.add_constant(Z)


def main() -> None:
    d = build()
    d.to_csv(ART / "xinjiang_data.csv", index=False)
    m = d.dropna(subset=FULL)
    rows = []
    for label, cols in (("OLS score, without prior voting", [c for c in FULL if c != "lean_china"]), ("OLS score, with prior voting", FULL)):
        r = sm.OLS(m["score"], std(m, cols)).fit(cov_type="HC1")
        for c in cols:
            lo, hi = r.conf_int().loc[c]
            rows.append({"model": label, "predictor": c, "coef": r.params[c], "ci_low": lo, "ci_high": hi, "p": r.pvalues[c], "n": len(m), "r2": r.rsquared})
    for label, y in (("logit ever supported China", "ever_support"), ("logit ever criticised China", "ever_condemn")):
        cols = FULL if y == "ever_support" else [c for c in FULL if c != "us_tie"]       # the tie is left out for 'criticised': too few tied states stayed silent to estimate it
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = sm.Logit(m[y], std(m, cols)).fit(disp=False, maxiter=200)
        for c in cols:
            lo, hi = r.conf_int().loc[c]
            rows.append({"model": label, "predictor": c, "coef": r.params[c], "ci_low": lo, "ci_high": hi, "p": r.pvalues[c], "n": len(m), "r2": r.prsquared})
    t = pd.DataFrame(rows)
    t.to_csv(ART / "xinjiang_tests.csv", index=False)
    print(f"{len(d)} states matched; with all predictors {len(m)}; not matched to a code: {d.attrs['unmatched']}")
    print("positions:", m["score"].value_counts().sort_index().to_dict(), "| ever supported", int(m.ever_support.sum()), "| ever criticised", int(m.ever_condemn.sum()))
    print(t.round(3).to_string(index=False))
    g = m.assign(finance=pd.qcut(m["china_finance_stock"], 3, labels=["low", "middle", "high"])).groupby("finance", observed=True).agg(
        states=("score", "size"), supported=("ever_support", "mean"), criticised=("ever_condemn", "mean"), mean_lean_china_2017=("lean_china", "mean"))
    print("\nBy Chinese finance received 2000-2017 (share of GDP), thirds:\n" + g.round(2).to_string())
    print("""
Caveats
- Coverage: three statements in 2019-2020; later pro-China lists were not published in open
  form. The positions come from a Wikipedia table, not from the UN documents themselves.
- Coding: signing is a choice by the government of the day; not signing either is treated
  as neutral, though it can mean many things. Finance is commitments, 2000-2017.
- Design: one cross-section. Prior voting alignment is itself partly a product of earlier
  Chinese presence, so controlling for it may take out some of what presence did; leaving
  it out credits presence with alignment that predates it. Both versions are shown.
- Unobservable: regime type and human-rights record are not in the model (voting lean and
  income stand in for them); private pressure from either side.""")


if __name__ == "__main__":
    main()
