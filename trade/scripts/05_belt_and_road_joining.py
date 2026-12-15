"""Trade step 05: what changes when a country joins the Belt and Road?

Joining dates: Nedopil (2025), "Countries of the Belt and Road Initiative" (Green Finance &
Development Center, Fudan; data/raw/bri_mou/; "likely" dates, often to the month). 152
countries joined between 2013 and 2025; the rest of the panel never did.

For each outcome the step estimates how far a country sits from its own average, net of
what happened to every country that year, in each year from five before joining to five
after (the year before joining is the reference; years further out are grouped at the
ends). Standard errors are clustered by country. Two summary tests per outcome:
- lead-up: are the years -5 to -2 jointly different from the reference year (a trend
  already under way before joining)?
- after: the mean of years 0 to +5 against the reference year.

Outcomes (step 02 panel, 2005-2024): China's share of the country's trade and of its
imports, the US share of trade, Chinese loans and grants as a share of GDP (capped at the
99th percentile, see step 03), and the UN voting lean toward China.

Because countries joined in different years, the pooled comparison above can mislead when
the effect differs by joining year. A second version ("stacked") handles each joining year
separately: joiners of that year are compared, over the window five years either side,
only with countries that had not joined by the end of the window, with country and year
effects of their own for each joining year; the after-minus-before difference is then
pooled across joining years, and reported for each year with at least ten joiners.

Writes artifacts/bri_event_study.csv, bri_event_tests.csv and bri_stacked_tests.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "artifacts"
K = 5
OUTCOMES = {"trade_share_china": "China's share of trade", "import_share_china": "China's share of imports", "trade_share_us": "US share of trade",
            "china_finance_gdp": "Chinese finance, share of GDP", "lean_china": "UN voting lean toward China"}


def load() -> pd.DataFrame:
    b = pd.read_excel(RAW / "bri_mou" / "25_05_BRI-countries-public.xlsx", sheet_name="BRI countries")
    b = b.rename(columns={"Country Code": "iso3", "Likely date of joining": "joined", "Likely date of exit": "left"})
    b["join_year"] = pd.to_datetime(b["joined"], errors="coerce").dt.year
    d = pd.read_csv(PROC / "influence_panel.csv")
    d = d[d["year"].between(2005, 2024)].merge(b[["iso3", "join_year"]], on="iso3", how="left")
    listed_undated = set(b.loc[b["join_year"].isna(), "iso3"])
    d = d[~d["iso3"].isin(listed_undated)]                       # joined, date unknown: neither treated nor a clean control
    d["china_finance_gdp"] = d["china_finance_gdp"].clip(upper=d["china_finance_gdp"].quantile(0.99))
    d["rel"] = (d["year"] - d["join_year"]).clip(-K - 1, K + 1)  # NaN for never-joiners
    return d


def event_fit(d: pd.DataFrame, y: str, sample: str) -> tuple[pd.DataFrame, dict]:
    s = d.dropna(subset=[y])
    if sample == "Africa":
        s = s[s["region"] == "Africa"]
    rels = [r for r in range(-K - 1, K + 2) if r != -1]
    E = pd.DataFrame({f"r{r}": (s["rel"] == r).astype(float) for r in rels}, index=s.index)
    X = pd.concat([E, pd.get_dummies(s["iso3"], drop_first=True, dtype=float), pd.get_dummies(s["year"], prefix="y", drop_first=True, dtype=float)], axis=1)
    m = sm.OLS(s[y].to_numpy(float), sm.add_constant(X.to_numpy(float))).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s["iso3"])[0]})
    idx = {r: 1 + j for j, r in enumerate(rels)}
    ci = m.conf_int()
    curve = pd.DataFrame([{"outcome": y, "sample": sample, "years_from_joining": r, "coef": m.params[idx[r]], "ci_low": ci[idx[r]][0], "ci_high": ci[idx[r]][1]} for r in rels]
                         + [{"outcome": y, "sample": sample, "years_from_joining": -1, "coef": 0.0, "ci_low": 0.0, "ci_high": 0.0}]).sort_values("years_from_joining")
    R = np.zeros((K - 1, len(m.params)))
    for j, r in enumerate(range(-K, -1)):
        R[j, idx[r]] = 1
    pre = m.wald_test(R, scalar=True, use_f=False)
    c = np.zeros(len(m.params))
    for r in range(0, K + 1):
        c[idx[r]] = 1 / (K + 1)
    post = m.t_test(c)
    test = {"outcome": y, "label": OUTCOMES[y], "sample": sample, "lead_up_p": float(pre.pvalue), "after_mean_change": float(post.effect[0]),
            "after_ci_low": float(post.conf_int()[0][0]), "after_ci_high": float(post.conf_int()[0][1]), "after_p": float(post.pvalue),
            "sd_outcome": s[y].std(), "joiners": s.loc[s["join_year"].notna(), "iso3"].nunique(), "never_joined": s.loc[s["join_year"].isna(), "iso3"].nunique(), "country_years": len(s)}
    return curve, test


def stacked(d: pd.DataFrame, y: str, cohorts: list[int], label: str) -> dict:
    parts = []
    for c in cohorts:
        w = d[d["year"].between(c - K, c + K) & d[y].notna()]
        treated = w["join_year"] == c
        clean = w["join_year"].isna() | (w["join_year"] > c + K)
        w = w[treated | clean].copy()
        w["treated"], w["post"] = (w["join_year"] == c).astype(float), (w["year"] >= c).astype(float)
        w["unit"], w["time"] = w["iso3"] + f"_{c}", w["year"].astype(str) + f"_{c}"
        parts.append(w)
    s = pd.concat(parts, ignore_index=True)
    s["did"] = s["treated"] * s["post"]
    yv, x = s[y].to_numpy(float), s["did"].to_numpy(float)
    for _ in range(200):                                    # sweep out unit and time effects by alternating demeaning
        for g in ("unit", "time"):
            k = pd.factorize(s[g])[0]
            n = np.bincount(k)
            yv = yv - (np.bincount(k, yv) / n)[k]
            x = x - (np.bincount(k, x) / n)[k]
    m = sm.OLS(yv, x).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s["iso3"])[0]})
    lo, hi = m.conf_int()[0]
    return {"outcome": y, "label": OUTCOMES[y], "joining_years": label, "change_after_joining": m.params[0], "ci_low": lo, "ci_high": hi, "p": m.pvalues[0],
            "joiners": int(s.loc[s["treated"] == 1, "iso3"].nunique()), "comparison_countries": int(s.loc[s["treated"] == 0, "iso3"].nunique())}


def main() -> None:
    d = load()
    curves, tests = [], []
    for sample in ("all countries", "Africa"):
        for y in OUTCOMES:
            c, t = event_fit(d, y, sample)
            curves.append(c); tests.append(t)
    pd.concat(curves, ignore_index=True).to_csv(ART / "bri_event_study.csv", index=False)
    t = pd.DataFrame(tests)
    t.to_csv(ART / "bri_event_tests.csv", index=False)
    print(t.drop(columns=["outcome"]).round(4).to_string(index=False))
    sizes = d.drop_duplicates("iso3")["join_year"].value_counts()
    all_c = sorted(int(c) for c in sizes.index if c + 1 <= 2024)
    big = [c for c in all_c if sizes[c] >= 10]
    st = [stacked(d, y, all_c, "all") for y in OUTCOMES] + [stacked(d, y, [c], str(c)) for c in big for y in OUTCOMES]
    st = pd.DataFrame(st)
    st.to_csv(ART / "bri_stacked_tests.csv", index=False)
    print("\nStacked version (each joining year against countries not yet joined):")
    print(st.drop(columns=["outcome"]).round(4).to_string(index=False))
    print("\nJoining years:", d.drop_duplicates("iso3")["join_year"].value_counts().sort_index().astype(int).to_dict())
    print("""
Caveats
- Coverage: 2005-2024; finance ends in 2023; countries that joined after 2019 have few
  later years; joiners listed without a date are left out.
- Coding: joining dates are 'likely' dates from one compiler, and signing a memorandum is a
  different act in different countries. Two thirds joined in 2017-2019, so 'years since
  joining' is hard to tell from the calendar for most of them.
- Design: countries join at different times and effects may differ by cohort; this
  two-way comparison can be biased when they do. Africa has only a handful of never-joiners
  as controls. A lead-up test that rejects means joining followed a trend, not caused it.
- Unobservable: why a country joined when it did.""")


if __name__ == "__main__":
    main()
