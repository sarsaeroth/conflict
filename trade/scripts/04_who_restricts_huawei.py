"""Trade step 04: who restricts Huawei?

The claim to test: a country's stance on Huawei in its 5G network follows its security tie
to the United States, not its trade dependence on China, and where the two pull in
opposite directions the security tie wins.

Outcome: the stance of 70 states on 15 October 2021, coded 1 (full use), 2 (open), 3
(partial restriction), 4 (full ban) by Christie, Jakobsen and Jakobsen (2023), transcribed
from their open-access article (data/raw/published_huawei_stance_christie2023/, CC BY).
Russia is in their list and is left out here because it is one of the three powers.

Predictors, all measured in 2017, the year before the first ban (Australia, August 2018):
- a security tie to the United States in 2017 (`us_pact_core`): NATO membership, a
  bilateral defence treaty (Australia, Japan, South Korea, the Philippines, Thailand), or
  Five Eyes membership (which adds New Zealand). Listed by hand below, because the COW
  alliance file ends in 2012 and omits the states that joined NATO from 2004. The COW
  coding is kept as a second version (`us_pact`); it counts the Rio Pact, which makes most
  of Latin America a formal ally, and still lists Pakistan;
- UN voting distance from the United States (step 02);
- China's share of the country's goods trade (step 02);
- log GDP per head (World Bank).

Tests: OLS of the 1-4 stance on standardised predictors (robust errors), an ordered logit
as a check on treating the scale as a number, and a two-by-two table of pact against high
or low trade dependence on China with a permutation test of each margin.

Writes artifacts/huawei_stance_data.csv, huawei_stance_tests.csv, huawei_stance_twoway.csv.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "artifacts"
ALLIANCES = ROOT.parent / "economy" / "data" / "raw" / "alliances" / "alliance_v4.1_by_directed_yearly.csv"
N_PERM = 10_000
NAMES = {"Czech Republic": "CZE", "The Netherlands": "NLD", "South Korea": "KOR", "Russia": "RUS", "Iran": "IRN", "Vietnam": "VNM", "Turkey": "TUR"}
NATO_2017 = "ALB BEL BGR CAN HRV CZE DNK EST FRA DEU GRC HUN ISL ITA LVA LTU LUX MNE NLD NOR POL PRT ROU SVK SVN ESP TUR GBR".split()
US_TIE = set(NATO_2017) | {"AUS", "JPN", "KOR", "PHL", "THA", "NZL"}
PRED = ["us_pact_core", "vote_distance_us", "trade_share_china", "log_gdp_pc"]


def build() -> pd.DataFrame:
    s = pd.read_csv(RAW / "published_huawei_stance_christie2023" / "huawei_stance_2021.csv")[["country", "stance"]]
    names = pd.read_csv(RAW / "fbic" / "Diplometrics_FBIC-excerpt_1995-2025_20261030.csv", usecols=["countrya", "iso3a"]).drop_duplicates()
    lookup = {**dict(zip(names["countrya"], names["iso3a"])), **NAMES}
    s["iso3"] = s["country"].map(lookup)
    assert s["iso3"].notna().all(), s[s["iso3"].isna()]
    p = pd.read_csv(PROC / "influence_panel.csv")
    p = p[p["year"] == 2017][["iso3", "region", "vote_distance_us", "vote_distance_china", "trade_share_china", "trade_share_us", "gdp_usd", "fbic_china", "fbic_us"]]
    pop = pd.read_csv(next((RAW / "wdi" / "SP.POP.TOTL").glob("API_*.csv")), skiprows=4)[["Country Code", "2017"]].rename(columns={"Country Code": "iso3", "2017": "pop"})
    cc = pd.read_csv(RAW / "unga_voting" / "IdealpointestimatesFP_2026FP.csv").sort_values("year").drop_duplicates("iso3c", keep="last")[["ccode", "iso3c"]].rename(columns={"iso3c": "iso3"})
    a = pd.read_csv(ALLIANCES, usecols=["ccode1", "ccode2", "defense", "year"])
    a = a[(a["year"] == 2012) & (a["defense"] == 1) & (a["ccode1"] == 2)]
    d = s.merge(p, on="iso3", how="left").merge(pop, on="iso3", how="left").merge(cc, on="iso3", how="left")
    d["us_pact"] = d["ccode"].isin(set(a["ccode2"])).astype(int)
    d["us_pact_core"] = d["iso3"].isin(US_TIE).astype(int)
    d["log_gdp_pc"] = np.log(d["gdp_usd"] / d["pop"])
    d["restricts"] = (d["stance"] >= 3).astype(int)
    return d[d["iso3"] != "RUS"].sort_values("iso3").reset_index(drop=True)


def perm_p(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    obs = y[x == 1].mean() - y[x == 0].mean()
    sims = np.array([(lambda z: z[x == 1].mean() - z[x == 0].mean())(rng.permutation(y)) for _ in range(N_PERM)])
    return obs, (np.sum(np.abs(sims) >= abs(obs) - 1e-12) + 1) / (N_PERM + 1)


def main() -> None:
    rng = np.random.default_rng(2026)
    d = build()
    d.to_csv(ART / "huawei_stance_data.csv", index=False)
    m = d.dropna(subset=PRED).copy()
    Z = (m[PRED] - m[PRED].mean()) / m[PRED].std()
    Z["us_pact_core"] = m["us_pact_core"]                                   # keep the 0/1 pact in its own units
    rows = []
    ols = sm.OLS(m["stance"], sm.add_constant(Z)).fit(cov_type="HC1")
    for x in PRED:
        lo, hi = ols.conf_int().loc[x]
        rows.append({"model": "OLS, stance 1-4", "predictor": x, "coef": ols.params[x], "ci_low": lo, "ci_high": hi, "p": ols.pvalues[x], "n": len(m)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ol = OrderedModel(m["stance"], Z, distr="logit").fit(method="bfgs", disp=False)
    for x in PRED:
        lo, hi = ol.conf_int().loc[x]
        rows.append({"model": "ordered logit", "predictor": x, "coef": ol.params[x], "ci_low": lo, "ci_high": hi, "p": ol.pvalues[x], "n": len(m)})
    Z2 = Z.rename(columns={"us_pact_core": "us_pact"}); Z2["us_pact"] = m["us_pact"]
    o2 = sm.OLS(m["stance"], sm.add_constant(Z2)).fit(cov_type="HC1")
    for x in Z2.columns:
        lo, hi = o2.conf_int().loc[x]
        rows.append({"model": "OLS, pact including the Rio Pact", "predictor": x, "coef": o2.params[x], "ci_low": lo, "ci_high": hi, "p": o2.pvalues[x], "n": len(m)})
    t = pd.DataFrame(rows)

    m["china_trade_high"] = (m["trade_share_china"] > m["trade_share_china"].median()).astype(int)
    two = m.groupby(["us_pact_core", "china_trade_high"]).agg(countries=("stance", "size"), mean_stance=("stance", "mean"), share_restricting=("restricts", "mean")).reset_index()
    two.to_csv(ART / "huawei_stance_twoway.csv", index=False)
    for x, label in (("us_pact_core", "pact vs none: share restricting"), ("china_trade_high", "high vs low China trade: share restricting")):
        obs, p = perm_p(m[x].to_numpy(), m["restricts"].to_numpy(float), rng)
        t.loc[len(t)] = {"model": "permutation, difference in share restricting", "predictor": x, "coef": obs, "ci_low": np.nan, "ci_high": np.nan, "p": p, "n": len(m)}
    al = m[m["us_pact_core"] == 1]
    obs, p = perm_p(al["china_trade_high"].to_numpy(), al["restricts"].to_numpy(float), rng)
    t.loc[len(t)] = {"model": "permutation, among pact states only", "predictor": "china_trade_high", "coef": obs, "ci_low": np.nan, "ci_high": np.nan, "p": p, "n": len(al)}
    t.to_csv(ART / "huawei_stance_tests.csv", index=False)
    print(t.round(3).to_string(index=False))
    print("\n" + two.round(2).to_string(index=False))
    print(f"\nPact states that did not restrict: {', '.join(m[(m.us_pact_core == 1) & (m.restricts == 0)]['country'])}")
    print(f"States without a pact that restricted: {', '.join(m[(m.us_pact_core == 0) & (m.restricts == 1)]['country'])}")
    print("""
Caveats
- Coverage: 70 states chosen by the article's authors (larger and better-documented
  states), one snapshot in October 2021; several have changed since.
- Coding: the stance is the authors' judgement from news reports; 'partial restriction'
  ranges from a core-network exclusion to an operator's own choice. The security tie is a
  hand list for 2017. Predictors are 2017 values.
- Unobservable: intelligence sharing, US pressure applied in private, and the installed
  base of Huawei equipment (the cost of a ban) are not measured.
- Pact, voting distance and income are strongly correlated; 69 countries cannot separate
  them cleanly.""")


if __name__ == "__main__":
    main()
