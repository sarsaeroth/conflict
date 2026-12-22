"""Tests H1 to H3 on European price levels and online buying (design fixed in conflict-zdj.14 before the data were opened)."""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
WINDOWS = [(2004, 2009), (2009, 2014), (2014, 2019)]
N_BOOT = 10_000


def fit(d, y, x, effects, level=None):
    """OLS of y on x with the named sets of effects; errors clustered by country.

    The effects (and the starting level, if given) are partialled out of y and x first, so the
    clustered variance is computed for the one coefficient and stays defined with 30 clusters.
    """
    d = d.dropna(subset=[y, x] + ([level] if level else []))
    Z = [np.ones((len(d), 1))]
    if level:
        Z.append(d[[level]].to_numpy(float))
    for e in effects:
        Z.append(pd.get_dummies(d[e], drop_first=True, dtype=float).to_numpy())
    Z = np.hstack(Z)
    yv, xv = d[y].to_numpy(float), d[x].to_numpy(float)
    ry = yv - Z @ np.linalg.lstsq(Z, yv, rcond=None)[0]
    rx = xv - Z @ np.linalg.lstsq(Z, xv, rcond=None)[0]
    sxx = rx @ rx
    b = rx @ ry / sxx
    u = ry - b * rx
    g = pd.factorize(d.country)[0]
    G = g.max() + 1
    score = np.bincount(g, weights=rx * u, minlength=G)
    k = np.linalg.matrix_rank(Z) + 1
    adj = G / (G - 1) * (len(d) - 1) / (len(d) - k)
    se = np.sqrt(adj * (score @ score)) / sxx
    from scipy import stats
    return {"b": b, "se": se, "p": 2 * stats.t.sf(abs(b / se), G - 1), "n": len(d), "countries": d.country.nunique()}


def windows(panel, price="pli", centre=False, spans=WINDOWS):
    """One row per country, category and window: gap at start and end, and mean take-up over the window."""
    p = panel[panel.group.isin(["heavy", "comparison"])].copy()
    p["lp"] = np.log(p[price] / 100)
    if centre:
        p["lp"] = p.lp - p.groupby(["category", "year"]).lp.transform("mean")
    p["gap"] = p.lp.abs()
    rows = []
    for a, b in spans:
        s = p[p.year == a].set_index(["country", "category"])
        e = p[p.year == b].set_index(["country", "category"])
        mid = p[p.year.between(a, b)].groupby(["country", "category"])
        w = pd.DataFrame({"gap0": s.gap, "gap1": e.gap, "lp0": s.lp, "lp1": e.lp,
                          "takeup": mid.takeup.mean().where(mid.takeup.count() >= 3),
                          "eu_sellers": mid.I_BFEU.mean().where(mid.I_BFEU.count() >= 3),
                          "world_sellers": mid.I_BFWRLD.mean().where(mid.I_BFWRLD.count() >= 3)}).reset_index()
        w["window"] = f"{a}-{b}"
        rows.append(w)
    w = pd.concat(rows, ignore_index=True)
    info = p.drop_duplicates("category").set_index("category")
    w["group"] = w.category.map(info.group)
    w["kind"] = w.category.map(info.kind_code)
    w["heavy"] = (w.group == "heavy").astype(float)
    w["dgap"] = w.gap1 - w.gap0
    w["dlp"] = w.lp1 - w.lp0
    w["takeup10"] = w.takeup / 10
    w["eu10_heavy"] = w.eu_sellers / 10 * w.heavy
    w["world10_heavy"] = w.world_sellers / 10 * w.heavy
    w["cw"] = w.country + " " + w.window
    w["kw"] = w.category + " " + w.window
    return w


def h1(panel):
    w = windows(panel)
    out = []
    def add(label, d, x="takeup10", effects=("cw", "kw"), level="gap0"):
        for lv, name in [(level, "with the starting gap"), (None, "without the starting gap")]:
            out.append({"check": label, "version": name, **fit(d, "dgap", x, list(effects), lv)})
    add("H1 as designed", w)
    add("gap measured from the mean of the 30 countries", windows(panel, centre=True))
    add("online-heavy goods against comparison goods (0/1)", w, x="heavy", effects=("cw",))
    for k in sorted(w.kind.unique()):
        add(f"without {k}", w[w.kind != k])
    loo = [fit(w[w.country != c], "dgap", "takeup10", ["cw", "kw"], "gap0")["b"] for c in sorted(w.country.unique())]
    out.append({"check": "leave one country out: lowest and highest estimate", "version": "with the starting gap",
                "b": min(loo), "se": np.nan, "p": np.nan, "n": max(loo), "countries": w.country.nunique() - 1})
    # placebo: 1999-2004 on the EU15-base series, against take-up in 2009
    pl = windows(panel.assign(pli=panel.pli_eu15), centre=True, spans=[(1999, 2004)])
    t09 = panel[panel.year == 2009].set_index(["country", "category"]).takeup
    pl["takeup10"] = pd.Series(list(zip(pl.country, pl.category))).map(t09).values / 10
    for lv, name in [("gap0", "with the starting gap"), (None, "without the starting gap")]:
        out.append({"check": "placebo: change 1999-2004 against take-up in 2009", "version": name,
                    **fit(pl, "dgap", "takeup10", ["country", "category"], lv)})
    return pd.DataFrame(out), w


def slopes(panel, year, countries):
    """Slope of log price on log income across countries, by group, with category effects."""
    out = {}
    d = panel[(panel.year == year) & panel.country.isin(countries)]
    for g in ["heavy", "comparison", "services"]:
        q = d[d.group == g]
        y = np.log(q.pli) - np.log(q.pli).groupby(q.category).transform("mean")
        x = np.log(q.income_eur) - np.log(q.income_eur).groupby(q.category).transform("mean")
        out[g] = float((x * y).sum() / (x * x).sum())
    return out


def h2(panel):
    ok = panel[panel.year.isin([2004, 2019])].dropna(subset=["pli", "income_eur"]).groupby("country").year.nunique()
    countries = np.array(sorted(ok[ok == 2].index))
    base = panel[panel.country.isin(countries) & panel.year.isin([2004, 2019])]
    a, b = slopes(base, 2004, countries), slopes(base, 2019, countries)
    d = (b["heavy"] - a["heavy"]) - (b["comparison"] - a["comparison"])
    # arrays of log price by country (rows) and category (columns), for resampling whole countries
    arr = {}
    for y in (2004, 2019):
        q = base[base.year == y]
        inc = np.log(q.drop_duplicates("country").set_index("country").income_eur.reindex(countries).to_numpy())
        for g in ("heavy", "comparison"):
            m = np.log(q[q.group == g].pivot(index="country", columns="category", values="pli").reindex(countries).to_numpy())
            arr[y, g] = (inc, m)
    def slope(inc, m):
        x = inc - inc.mean()
        return float((x[:, None] * (m - m.mean(axis=0))).sum() / (m.shape[1] * (x @ x)))
    assert abs(slope(*arr[2004, "heavy"]) - a["heavy"]) < 1e-9
    rng = np.random.default_rng(2026)
    draws = np.empty(N_BOOT)
    for i in range(N_BOOT):
        pick = rng.integers(0, len(countries), len(countries))
        s_ = {k: slope(v[0][pick], v[1][pick]) for k, v in arr.items()}
        draws[i] = (s_[2019, "heavy"] - s_[2004, "heavy"]) - (s_[2019, "comparison"] - s_[2004, "comparison"])
    p = float((np.abs(draws - d) >= abs(d)).mean())
    res = pd.DataFrame([{"statistic": "change in slope 2004 to 2019, online-heavy minus comparison goods", "value": d,
                         "boot_se": draws.std(), "p": p, "countries": len(countries),
                         "slope_heavy_2004": a["heavy"], "slope_heavy_2019": b["heavy"],
                         "slope_comparison_2004": a["comparison"], "slope_comparison_2019": b["comparison"],
                         "slope_services_2004": a["services"], "slope_services_2019": b["services"]}])
    yearly = []
    for y in range(2003, 2020):
        cs = panel[(panel.year == y)].dropna(subset=["pli", "income_eur"]).country.unique()
        yearly.append({"year": y, "countries": len(cs), **slopes(panel, y, cs)})
    # description: spread across countries of prices and of what income buys
    q = panel[panel.country.isin(countries) & panel.group.isin(["heavy", "comparison", "services"])].copy()
    q["lp"] = np.log(q.pli / 100)
    g = q.groupby(["group", "country", "year"]).agg(lp=("lp", "mean"), income=("income_eur", "first")).reset_index()
    g["afford"] = np.log(g.income) - g.lp
    spread = g.groupby(["group", "year"]).agg(sd_log_price=("lp", "std"), sd_log_income_over_price=("afford", "std"),
                                               sd_log_income=("income", lambda s: np.log(s).std())).reset_index()
    return res, pd.DataFrame(yearly), spread


def h3(panel):
    w = windows(panel, spans=WINDOWS[1:])
    out = []
    for lv, name in [("gap0", "with the starting level"), (None, "without the starting level")]:
        out.append({"test": "H3a sellers in other EU countries: change in gap, online-heavy against comparison goods", "version": name,
                    **fit(w, "dgap", "eu10_heavy", ["cw", "kw"], lv)})
    for lv, name in [("lp0", "with the starting level"), (None, "without the starting level")]:
        out.append({"test": "H3b sellers outside the EU: change in log price, online-heavy against comparison goods", "version": name,
                    **fit(w, "dlp", "world10_heavy", ["cw", "kw"], lv)})
    return pd.DataFrame(out)


def main():
    panel = pd.read_csv(ROOT / "data" / "processed" / "price_panel.csv")
    t1, w = h1(panel)
    t1.to_csv(ART / "h1_tests.csv", index=False, float_format="%.5g")
    w.groupby(["window", "group"]).agg(rows=("dgap", "size"), mean_gap_start=("gap0", "mean"), mean_change=("dgap", "mean"),
                                       mean_takeup=("takeup", "mean")).reset_index().to_csv(ART / "gap_by_window.csv", index=False, float_format="%.5g")
    t2, yearly, spread = h2(panel)
    t2.to_csv(ART / "h2_test.csv", index=False, float_format="%.5g")
    yearly.to_csv(ART / "price_income_slopes_by_year.csv", index=False, float_format="%.5g")
    spread.to_csv(ART / "spread_by_year.csv", index=False, float_format="%.5g")
    t3 = h3(panel)
    t3.to_csv(ART / "h3_tests.csv", index=False, float_format="%.5g")
    cars = panel[panel.group == "cars"].assign(lp=lambda d: np.log(d.pli / 100)).groupby("year").agg(
        sd_log_price=("lp", "std"), countries=("country", "nunique")).reset_index()
    cars.to_csv(ART / "cars_spread_by_year.csv", index=False, float_format="%.5g")

    d1 = t1[t1.check == "H1 as designed"].set_index("version")
    stands = (d1.b < 0).all() and d1.loc["with the starting gap", "p"] < .05
    head = [{"claim": "H1 price gaps shrink with online buying of that kind", "expected": "negative",
             "b": d1.loc["with the starting gap", "b"], "p": d1.loc["with the starting gap", "p"],
             "b_other_end_of_bracket": d1.loc["without the starting gap", "b"]},
            {"claim": "H2 prices of online-heavy goods follow income less over time", "expected": "negative",
             "b": t2.value[0], "p": t2.p[0], "b_other_end_of_bracket": np.nan}]
    for key, lab in [("H3a", "H3a gaps shrink with buying from sellers in other EU countries"),
                     ("H3b", "H3b prices fall with buying from sellers outside the EU")]:
        q = t3[t3.test.str.startswith(key)].set_index("version")
        head.append({"claim": lab, "expected": "negative", "b": q.loc["with the starting level", "b"],
                     "p": q.loc["with the starting level", "p"], "b_other_end_of_bracket": q.loc["without the starting level", "b"]})
    head = pd.DataFrame(head)
    head["p_adjusted"] = multipletests(head.p, method="fdr_bh")[1]
    head["p_any_dependence"] = multipletests(head.p, method="fdr_by")[1]
    head["sign_as_expected_at_both_ends"] = (head.b < 0) & ((head.b_other_end_of_bracket < 0) | head.b_other_end_of_bracket.isna())
    head.to_csv(ART / "headline_tests.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 250, "display.max_colwidth", 90)
    print(t1.to_string(index=False)); print(); print(t2.T.to_string()); print(); print(t3.to_string(index=False)); print()
    print(head.to_string(index=False)); print("H1 stands by the bracket rule:", bool(stands))
    print(spread[spread.year.isin([2004, 2019])].to_string(index=False))
    print(cars[cars.year.isin([2003, 2004, 2019])].to_string(index=False))


if __name__ == "__main__":
    main()
