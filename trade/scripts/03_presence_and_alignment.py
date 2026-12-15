"""Trade step 03: does Chinese finance redirect trade, and does presence buy alignment?

Uses data/processed/influence_panel.csv (step 02), 2000-2023. Each test compares a country
with its own other years (country effects) in the same calendar year as everyone else
(year effects), and asks whether presence comes BEFORE the change, with standard errors
clustered by country:

1. Finance then trade. Change in China's share of the country's trade over the next three
   years, on Chinese loans and grants committed in the three years up to now (share of GDP).
2. Displacement. The same for the United States' share: does it fall when China's finance
   arrives, or does Chinese trade add to it?
3. Presence then alignment. Change in the country's UN voting lean toward China over the
   next three years, on finance in the three years up to now, and on the change in China's
   trade share over those years.
4. Direction check. Finance in the NEXT three years on today's voting lean: does money
   follow alignment instead?

Each is run on all countries and on Africa alone.

Yearly finance is capped at its 99th percentile. Without the cap one country decides the
all-country result: loans to ship-owning companies registered in the Marshall Islands (a
flag registry, GDP about $0.2bn) come to several times its GDP every year. Test 3 is also
reported uncapped, to show the size of that artefact.
Writes artifacts/presence_tests.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
PROC, ART = ROOT / "data" / "processed", ROOT / "artifacts"
H = 3


def prepare() -> pd.DataFrame:
    d = pd.read_csv(PROC / "influence_panel.csv").sort_values(["iso3", "year"])
    d = d[d["year"].between(1997, 2024)]
    full = pd.MultiIndex.from_product([d["iso3"].unique(), range(1997, 2025)], names=["iso3", "year"])
    d = d.set_index(["iso3", "year"]).reindex(full).reset_index()            # a gap in years must not be skipped over by shift()
    g = d.groupby("iso3")
    for c in ("china_finance_gdp", "china_infrastructure_gdp"):
        d[c + "_raw"] = d[c]
        d[c] = d[c].clip(upper=d[c].quantile(0.99))      # see the note on the Marshall Islands in the docstring
    d["fin_past_raw"] = g["china_finance_gdp_raw"].transform(lambda s: s.rolling(H, min_periods=H).sum())
    d["fin_past"] = g["china_finance_gdp"].transform(lambda s: s.rolling(H, min_periods=H).sum())           # years t-2..t
    d["infra_past"] = g["china_infrastructure_gdp"].transform(lambda s: s.rolling(H, min_periods=H).sum())
    d["fin_next"] = g["fin_past"].shift(-H)                                                                   # years t+1..t+3
    for c in ("trade_share_china", "trade_share_us", "lean_china", "vote_distance_china", "vote_distance_us"):
        d[f"d_{c}_next"] = g[c].shift(-H) - d[c]
        d[f"d_{c}_past"] = d[c] - g[c].shift(H)
    return d


def fit(d: pd.DataFrame, y: str, xs: list[str], label: str, sample: str) -> list[dict]:
    s = d.dropna(subset=[y] + xs)
    if sample == "Africa":
        s = s[s["region"] == "Africa"]
    X = pd.concat([s[xs], pd.get_dummies(s["iso3"], drop_first=True, dtype=float), pd.get_dummies(s["year"], prefix="y", drop_first=True, dtype=float)], axis=1)
    m = sm.OLS(s[y].to_numpy(float), sm.add_constant(X.to_numpy(float))).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s["iso3"])[0]})
    out = []
    for j, x in enumerate(xs, 1):
        ci = m.conf_int()[j]
        out.append({"test": label, "sample": sample, "outcome": y, "predictor": x, "coef": m.params[j], "ci_low": ci[0], "ci_high": ci[1], "p": m.pvalues[j],
                    "sd_outcome": s[y].std(), "sd_predictor": s[x].std(), "effect_of_one_sd_in_outcome_sds": m.params[j] * s[x].std() / s[y].std(),
                    "countries": s["iso3"].nunique(), "country_years": len(s)})
    return out


def main() -> None:
    d = prepare()
    rows = []
    for sample in ("all countries", "Africa"):
        rows += fit(d, "d_trade_share_china_next", ["fin_past"], "1 finance then China's trade share", sample)
        rows += fit(d, "d_trade_share_china_next", ["infra_past"], "1b infrastructure finance then China's trade share", sample)
        rows += fit(d, "d_trade_share_us_next", ["fin_past"], "2 finance then the US trade share", sample)
        rows += fit(d, "d_lean_china_next", ["fin_past", "d_trade_share_china_past"], "3 finance and trade then voting lean toward China", sample)
        rows += fit(d, "d_vote_distance_china_next", ["fin_past", "d_trade_share_china_past"], "3b the same, distance to China alone", sample)
        rows += fit(d, "d_lean_china_next", ["fin_past_raw", "d_trade_share_china_past"], "3c as 3, finance uncapped (artefact check)", sample)
        rows += fit(d, "fin_next", ["lean_china"], "4 voting lean then later finance (direction check)", sample)
    t = pd.DataFrame(rows)
    t.to_csv(ART / "presence_tests.csv", index=False)
    print(t[["test", "sample", "predictor", "coef", "ci_low", "ci_high", "p", "effect_of_one_sd_in_outcome_sds", "countries", "country_years"]].round(4).to_string(index=False))
    print("""
Reading the units: finance is a share of GDP summed over three years (0.10 = ten per cent of
one year's GDP); trade shares run 0 to 1; voting lean is in ideal-point units (the whole
range between the United States and China is about 3).

Caveats
- Coverage: 2000-2023, so the last outcome window starts in 2020-21; finance is
  commitments from one tracker; trade is goods only.
- Coding: three-year windows are a fixed choice; a year with no finance record is zero.
- Design: country and year effects remove fixed differences and common shocks, and the
  predictor is dated before the outcome, but a third factor that changes within a country
  (a new government, a commodity boom, a sanctions episode) can drive both. This is
  sequence, not proof of cause.
- Unobservable: what the country asked for and what China refused; private investment.""")


if __name__ == "__main__":
    main()
