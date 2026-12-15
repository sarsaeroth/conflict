"""Trade step 07: does GATT/WTO membership still go with more trade, on data through 2025?

Step 01 reproduced Goldstein, Rivers and Tomz (2007) on their data, which end in 2004. In
their own estimates the effect shrinks round by round and is near zero after 1994. This
step builds a fresh panel from open sources and asks whether that holds through 2025.

Panel: imports of country i from country j, 1948-2025 (IMF trade statistics, CIF, current
US dollars, from Our World in Data's catalogue copy; data/raw/imf_imts_owid/), joined to
CEPII Gravity V202211 (data/raw/cepii_gravity/) for membership of the GATT or WTO, trade
agreements, EU membership, colonial dependence and GDP. CEPII ends in 2021: for 2022-2025
membership and agreements are carried forward (Comoros and Timor-Leste, which joined in
August 2024, are added by hand) and GDP comes from the World Bank (data/raw/wdi/).

Membership here is FORMAL membership only. The original paper's point was that colonies
and de facto and provisional participants should count too; those statuses had ended by
the mid-1990s, so from 1995 formal membership and participation are nearly the same thing.
For earlier decades the formal-only figures below understate participation, as the paper
showed, and are given for comparison with its Table 1, not as a new estimate.

Model, as in the paper: log imports on 'both members' and 'only one a member', a trade
agreement between the pair, both in the EU, colonial dependence and the log product of
GDPs, with an effect for every directed pair and every year; errors clustered by pair.
Membership effects are estimated overall and separately by period.

Writes data/processed/wto_panel.parquet (git-ignored; rebuilt by this step),
artifacts/wto_extension_tests.csv and wto_extension_coverage.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "artifacts"
PERIODS = [(1948, 1966, "1948-66"), (1967, 1978, "1967-78"), (1979, 1994, "1979-94"), (1995, 2004, "1995-2004"), (2005, 2014, "2005-14"), (2015, 2025, "2015-25")]
NEW_2024 = {"COM", "TLS"}
CONTROLS = ["fta", "eu_both", "col_dep", "log_gdp_product"]


def build() -> pd.DataFrame:
    t = pd.read_parquet(RAW / "imf_imts_owid" / "meadow_trade.parquet")
    t = t[t["indicator"].astype(str).str.startswith("Imports of goods, Cost insurance freight")]
    t = pd.DataFrame({"iso3_d": t["country"].astype(str), "iso3_o": t["counterpart_country"].astype(str), "year": t["year"].astype(int), "imports": t["value"].astype(float)})
    t = t[(t["iso3_d"].str.len() == 3) & (t["iso3_o"].str.len() == 3) & (t["imports"] > 0)]

    g = pyreadr.read_r(str(RAW / "cepii_gravity" / "unpacked" / "Gravity_V202211.rds"))[None]
    g = g[["year", "iso3_o", "iso3_d", "country_exists_o", "country_exists_d", "gatt_o", "gatt_d", "wto_o", "wto_d", "eu_o", "eu_d", "fta_wto", "col_dep", "gdp_o", "gdp_d"]]
    g = g[(g["country_exists_o"] == 1) & (g["country_exists_d"] == 1) & (g["iso3_o"] != g["iso3_d"])].drop(columns=["country_exists_o", "country_exists_d"])
    g = g.drop_duplicates(["year", "iso3_o", "iso3_d"])
    last = g[g["year"] == 2021]
    ext = pd.concat([last.assign(year=y) for y in range(2022, 2026)], ignore_index=True)
    for side in ("o", "d"):
        ext.loc[(ext["year"] >= 2024) & ext[f"iso3_{side}"].isin(NEW_2024), f"wto_{side}"] = 1
    w = pd.read_csv(next((RAW / "wdi" / "NY.GDP.MKTP.CD").glob("API_*.csv")), skiprows=4)
    w = w.melt(id_vars=["Country Code"], value_vars=[str(y) for y in range(2022, 2026)], var_name="year", value_name="gdp")
    w["year"], w["gdp"] = w["year"].astype(int), w["gdp"] / 1000.0                 # CEPII GDP is in thousands of current dollars
    for side in ("o", "d"):
        ext = ext.drop(columns=[f"gdp_{side}"]).merge(w.rename(columns={"Country Code": f"iso3_{side}", "gdp": f"gdp_{side}"}), on=[f"iso3_{side}", "year"], how="left")
    g = pd.concat([g, ext], ignore_index=True)

    d = t.merge(g, on=["year", "iso3_o", "iso3_d"], how="inner")
    m_o = ((d["gatt_o"] == 1) | (d["wto_o"] == 1)).astype(float)
    m_d = ((d["gatt_d"] == 1) | (d["wto_d"] == 1)).astype(float)
    d["both_in"], d["one_in"] = m_o * m_d, ((m_o + m_d) == 1).astype(float)
    d["fta"], d["eu_both"] = d["fta_wto"].fillna(0).astype(float), ((d["eu_o"] == 1) & (d["eu_d"] == 1)).astype(float)
    d["col_dep"] = d["col_dep"].fillna(0).astype(float)
    d["log_imports"] = np.log(d["imports"])
    d["log_gdp_product"] = np.log(d["gdp_o"].astype(float)) + np.log(d["gdp_d"].astype(float))
    d["pair"] = d["iso3_d"] + "_" + d["iso3_o"]
    d = d[["pair", "iso3_d", "iso3_o", "year", "log_imports", "both_in", "one_in"] + CONTROLS]
    d.to_parquet(PROC / "wto_panel.parquet", index=False)
    return d


def twoway(d: pd.DataFrame, y: str, xs: list[str]) -> pd.DataFrame:
    """OLS with pair and year effects (alternating demeaning), errors clustered by pair."""
    s = d.dropna(subset=[y] + xs)
    s = s[s.groupby("pair")["year"].transform("size") > 1]
    M = s[[y] + xs].to_numpy(float)
    kp, ky = pd.factorize(s["pair"])[0], pd.factorize(s["year"])[0]
    np_, ny = np.bincount(kp), np.bincount(ky)
    for _ in range(100):
        before = M.copy()
        for k, n in ((kp, np_), (ky, ny)):
            for j in range(M.shape[1]):
                M[:, j] -= (np.bincount(k, M[:, j]) / n)[k]
        if np.abs(M - before).max() < 1e-9:
            break
    m = sm.OLS(M[:, 0], M[:, 1:]).fit(cov_type="cluster", cov_kwds={"groups": kp})
    ci = m.conf_int()
    return pd.DataFrame({"predictor": xs, "coef": m.params, "ci_low": ci[:, 0], "ci_high": ci[:, 1], "p": m.pvalues, "rows": len(s), "pairs": int(kp.max() + 1)})


def main() -> None:
    d = build()
    cov = d.groupby(pd.cut(d["year"], [p[0] - 1 for p in PERIODS] + [2025], labels=[p[2] for p in PERIODS]), observed=True).agg(
        rows=("pair", "size"), pairs=("pair", "nunique"), importers=("iso3_d", "nunique"), both_in=("both_in", "mean"), one_in=("one_in", "mean"), fta=("fta", "mean")).reset_index(names="period")
    cov.to_csv(ART / "wto_extension_coverage.csv", index=False)
    print(cov.round(3).to_string(index=False))

    out = []
    r = twoway(d[d["year"] <= 2004], "log_imports", ["both_in", "one_in"] + CONTROLS); r.insert(0, "model", "1948-2004, formal membership (compare the paper's Table 1: 0.07)"); out.append(r)
    r = twoway(d, "log_imports", ["both_in", "one_in"] + CONTROLS); r.insert(0, "model", "1948-2025, formal membership"); out.append(r)
    xs = []
    for a, b, lab in PERIODS:
        inp = d["year"].between(a, b).astype(float)
        d[f"both_in {lab}"], d[f"one_in {lab}"] = d["both_in"] * inp, d["one_in"] * inp
        xs += [f"both_in {lab}", f"one_in {lab}"]
    r = twoway(d, "log_imports", xs + CONTROLS); r.insert(0, "model", "1948-2025, membership effect by period"); out.append(r)
    r = twoway(d[d["year"] >= 1995], "log_imports", ["both_in", "one_in"] + CONTROLS); r.insert(0, "model", "1995-2025 only (joiners of the WTO era)"); out.append(r)
    t = pd.concat(out, ignore_index=True)
    t["pct_change_in_trade"] = 100 * (np.exp(t["coef"]) - 1)
    t.to_csv(ART / "wto_extension_tests.csv", index=False)
    print("\n" + t.round(3).to_string(index=False))
    print("""
Caveats
- Coverage: only pairs and years with positive recorded imports; early decades are thin and
  cover richer importers. Trade agreements and membership after 2021 are carried forward.
- Coding: formal membership only (see the docstring); no currency-union or preference
  (GSP) controls, which the paper had; GDP and imports are in current dollars, with year
  effects taking out the common price level.
- Design: pair and year effects, as in the paper. This does not control for each country's
  changing openness to all partners; the modern standard (importer-year and exporter-year
  effects) cannot estimate a membership effect at all once nearly everyone is a member.
  After 1995 the estimate rests on the few dozen states that joined late (China 2001,
  Saudi Arabia 2005, Vietnam 2007, Russia 2012 and others), whose accession came with
  wider reform.
- Unobservable: why a state joined when it did (step 08 looks at trade before joining).""")


if __name__ == "__main__":
    main()
