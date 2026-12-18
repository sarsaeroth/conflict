"""Training step 03: does security support go with ideological alignment or with trade, and which of the two follows it? (design in conflict-zdj.9.14)

Selection: one row per country, mean training or support on mean UN voting distance from the provider and the provider's mean share of the country's trade, both in standard deviations.
What follows: the change in voting distance and in trade share over the next five years on training or support, country and year held fixed; the same on the five years before as a placebo.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
CASES = [("US training, 1999-2018", "us", "log_trainees", 1999, 2018), ("US support, 1950-2012", "us", "support", 1950, 2012),
         ("Chinese support, 1972-2012", "china", "support", 1972, 2012), ("Russian support, 1950-2012", "russia", "support", 1950, 2012)]
X = ["vote_distance", "trade_share"]


def z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std()


def selection(d: pd.DataFrame, y: str) -> tuple[pd.DataFrame, object]:
    k = d.dropna(subset=[y, *X, "log_gdp", "log_population", "region"])
    m = k.groupby("iso3").agg(y=(y, "mean"), vote_distance=("vote_distance", "mean"), trade_share=("trade_share", "mean"), log_gdp=("log_gdp", "mean"),
                              log_population=("log_population", "mean"), region=("region", "first"), years=("year", "size"))
    m = m[m.years >= 5]
    for c in ["y", *X]:
        m[c] = z(m[c])
    return m, smf.ols("y ~ vote_distance + trade_share + log_gdp + log_population + C(region)", m).fit(cov_type="HC3")


def within(d: pd.DataFrame, y: str) -> object:
    k = d.sort_values(["iso3", "year"]).copy()
    for c in X:
        k[c + "_before"] = k.groupby("iso3")[c].shift()
    k = k.dropna(subset=[y, "vote_distance_before", "trade_share_before", "log_gdp", "log_population"])
    for c in [y, "vote_distance_before", "trade_share_before"]:
        k[c] = z(k[c])
    return smf.ols(f"{y} ~ vote_distance_before + trade_share_before + log_gdp + log_population + C(iso3) + C(year)", k).fit(cov_type="cluster", cov_kwds={"groups": k.iso3.astype("category").cat.codes})


def follows(d: pd.DataFrame, y: str, outcome: str, ahead: bool, level: bool = False) -> tuple[float, float, float, int, int]:
    k = d.sort_values(["iso3", "year"]).copy()
    g = k.groupby("iso3")[outcome]
    full = k.groupby("iso3").year.shift(-5).eq(k.year + 5) if ahead else k.groupby("iso3").year.shift(5).eq(k.year - 5)
    k["change"] = ((g.shift(-5) - k[outcome]) if ahead else (k[outcome] - g.shift(5))).where(full)
    k = k.dropna(subset=["change", y, "log_gdp", "log_population"])
    k["change"], k["x"] = k.change / d[outcome].std(), z(k[y])
    k["level"] = k[outcome] / d[outcome].std()  # where the country stood; a country near the provider can only drift away
    m = smf.ols("change ~ x + log_gdp + log_population + C(iso3) + C(year)" + (" + level" if level else ""), k).fit(cov_type="cluster", cov_kwds={"groups": k.iso3.astype("category").cat.codes})
    return m.params["x"], m.bse["x"], m.pvalues["x"], int(m.nobs), k.iso3.nunique()


def main() -> None:
    p = pd.read_csv(ROOT / "data/processed/provider_panel.csv")
    sel, wit, fol = [], [], []
    for label, who, y, first, last in CASES:
        d = p[p.provider.eq(who) & p.year.between(first, last)]
        m, f = selection(d, y)
        w = within(d, y)
        for term, name in (("vote_distance", "UN voting distance from the provider"), ("trade_share", "provider's share of the country's trade")):
            sel.append((label, name, f.params[term], f.bse[term], f.pvalues[term], len(m)))
            wit.append((label, name, w.params[term + "_before"], w.bse[term + "_before"], w.pvalues[term + "_before"], int(w.nobs)))
        if who == "us":
            for outcome, name in (("vote_distance", "UN voting distance from the US"), ("trade_share", "US share of the country's trade")):
                for ahead in (True, False):
                    fol.append((label, name, "next five years" if ahead else "five years before (placebo)", *follows(d, y, outcome, ahead)))
    s = pd.DataFrame(sel, columns=["case", "predictor", "b", "se", "p", "countries"])
    s["p_holm"] = multipletests(s.p, method="holm")[1]
    s.round(4).to_csv(ART / "selection_tests.csv", index=False)
    w = pd.DataFrame(wit, columns=["case", "predictor", "b", "se", "p", "country_years"])
    w.round(4).to_csv(ART / "selection_within_country.csv", index=False)
    f = pd.DataFrame(fol, columns=["case", "outcome", "window", "b", "se", "p", "country_years", "countries"])
    main_rows = f.window.eq("next five years")
    f.loc[main_rows, "p_holm"] = multipletests(f.p[main_rows], method="holm")[1]
    f.round(4).to_csv(ART / "what_follows_tests.csv", index=False)
    # Added after the results were seen
    extra = []
    us = p[p.provider.eq("us")]
    for label, y, first, last in (("US training, 1999-2018", "log_trainees", 1999, 2018), ("US support, 1950-2012", "support", 1950, 2012)):
        for outcome in X:
            extra.append((label, f"next five years, {outcome}, starting level held fixed", *follows(us[us.year.between(first, last)], y, outcome, True, level=True)[:4]))
    ru = p[p.provider.eq("russia")]
    for label, first, last in (("Russian support, 1950-1990", 1950, 1990), ("Russian support, 1992-2012", 1992, 2012), ("US support, 1950-1990", 1950, 1990), ("US support, 1992-2012", 1992, 2012)):
        d = (ru if label.startswith("Russian") else us)
        m, fit = selection(d[d.year.between(first, last)], "support")
        for term in X:
            extra.append((label, f"selection, {term}", fit.params[term], fit.bse[term], fit.pvalues[term], len(m)))
    soviet = "ARM AZE BLR EST GEO KAZ KGZ LTU LVA MDA TJK TKM UKR UZB".split()
    for label, d in (("Russian support, 1992-2012, without former Soviet states", ru[~ru.iso3.isin(soviet)]), ("Chinese support, 1992-2012", p[p.provider.eq("china")])):
        m, fit = selection(d[d.year.between(1992, 2012)], "support")
        for term in X:
            extra.append((label, f"selection, {term}", fit.params[term], fit.bse[term], fit.pvalues[term], len(m)))
    e = pd.DataFrame(extra, columns=["case", "check", "b", "se", "p", "n"])
    e.round(4).to_csv(ART / "added_checks.csv", index=False)
    pd.set_option("display.width", 250)
    print(e.round(3).to_string(index=False))

    for t in (s, w, f):
        print(t.round(3).to_string(index=False), "\n")


if __name__ == "__main__":
    main()
