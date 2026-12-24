"""Tests H8 to H10 on shop prices by UK region (design fixed in conflict-zdj.14.3 before any price was analysed).

H8: did the spread of shop prices across the 12 regions fall more for goods people buy online than for food?
H9: do online-heavy goods sit closer to the national price where and when more people buy online?
H10: do prices of online-heavy goods follow regional income less than prices of services?
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
PRO = ROOT / "data" / "processed"
N_PERM = 10_000
N_TRIAL = 1_000
YEARS = list(range(2010, 2020))
REGIONS = 12
MIN_ITEMS = 20       # a variant with fewer items in either group is listed, not tested


def spreads(d, kind="all", min_shops=5):
    """One row per item and year priced in all 12 regions: spread of regional mean log prices, raw and net of noise."""
    d = d[(d.shops_kind == kind) & (d.shops >= min_shops)]
    g = d.groupby(["item", "group", "year"])
    out = g.agg(regions=("region", "nunique"), raw=("mean_lp", lambda m: m.var(ddof=1)), shops=("shops", "mean"),
                noise=("mean_lp", "size")).reset_index()
    noise = (d.sd_lp ** 2 / d.shops).groupby([d.item, d.year]).mean().rename("noise_var").reset_index()
    out = out.drop(columns="noise").merge(noise, on=["item", "year"])
    out = out[out.regions == REGIONS]
    out["net"] = out.raw - out.noise_var
    return out


def trend_test(s, col, rng, balanced=True, pair=("heavy", "comparison")):
    """Each item's straight-line change in spread from 2010 to 2019; online-heavy items against food items."""
    s = s[s.group.isin(pair)]
    if balanced:
        n = s.groupby("item").year.nunique()
        s = s[s.item.isin(n[n == len(YEARS)].index)]
    else:
        n = s.groupby("item").year.nunique()
        s = s[s.item.isin(n[n >= 5].index)]
    t = (s.year - 2010) / 9

    def slope(q):
        x = (q.year - 2010) / 9
        x = x - x.mean()
        return float((x * (q[col] - q[col].mean())).sum() / (x * x).sum())

    sl = s.groupby(["item", "group"]).apply(slope, include_groups=False).rename("slope").reset_index()
    a, b = sl[sl.group == pair[0]].slope.to_numpy(), sl[sl.group == pair[1]].slope.to_numpy()
    if min(len(a), len(b)) < MIN_ITEMS:
        raise ValueError(f"{len(a)} and {len(b)} items")
    diff = a.mean() - b.mean()
    allv, na = np.concatenate([a, b]), len(a)
    draws = np.empty(N_PERM)
    for i in range(N_PERM):
        v = rng.permutation(allv)
        draws[i] = v[:na].mean() - v[na:].mean()
    start = s[s.year <= 2011].groupby("group")[col].mean()
    return {"b": diff, "se": float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))),
            "p": float(stats.ttest_ind(a, b, equal_var=False).pvalue), "p_shuffled": float((np.abs(draws) >= abs(diff)).mean()),
            "change_first": a.mean(), "change_second": b.mean(), "items_first": len(a), "items_second": len(b),
            "level_2010_11_first": start.get(pair[0], np.nan), "level_2010_11_second": start.get(pair[1], np.nan)}, sl


def h8(d, rng):
    rows = []
    main = spreads(d)
    res, slopes = trend_test(main, "net", rng)
    rows.append({"check": "as designed: spread net of sampling noise, items in all ten years", **res})
    variants = [("raw spread, noise left in", main, "raw", True),
                ("at least 10 shops in every region", spreads(d, min_shops=10), "net", True),
                ("chains only", spreads(d, "chain"), "net", True),
                ("independents only", spreads(d, "independent"), "net", True),
                ("without sale quotes", spreads(d, "all, no sale quotes"), "net", True),
                ("all items with five or more years", main, "net", False),
                ("placebo: regions shuffled inside item and year", spreads(d, "all, regions shuffled"), "net", True)]
    for label, s, col, bal in variants:
        try:
            rows.append({"check": label, **trend_test(s, col, rng, bal)[0]})
        except ValueError as e:      # too few items for a variant
            rows.append({"check": f"{label}: too few items ({e})"})
    sd = main.assign(sd=np.sqrt(main.net.clip(lower=0)))
    rows.append({"check": "standard deviation in place of variance (negative values set to zero)", **trend_test(sd, "sd", rng)[0]})
    rows.append({"check": "services against food (description)", **trend_test(main, "net", rng, pair=("services", "comparison"))[0]})
    # yearly description
    n = main.groupby("item").year.nunique()
    bal = main[main.item.isin(n[n == len(YEARS)].index)]
    by = bal.groupby(["group", "year"]).agg(items=("item", "nunique"), mean_net=("net", "mean"), mean_raw=("raw", "mean"),
                                           mean_shops=("shops", "mean"), share_negative=("net", lambda v: (v < 0).mean())).reset_index()
    by["sd_net"] = np.sqrt(by.mean_net.clip(lower=0))
    pl = spreads(d, "all, regions shuffled")
    pl = pl[pl.item.isin(bal.item.unique())].groupby(["group", "year"]).agg(placebo_net=("net", "mean"), placebo_raw=("raw", "mean")).reset_index()
    by = by.merge(pl, on=["group", "year"], how="left")
    return pd.DataFrame(rows), by, res


def deviations(d, min_shops=5):
    a = d[(d.shops_kind == "all") & (d.shops >= min_shops)].copy()
    a["regions"] = a.groupby(["item", "year"]).region.transform("nunique")
    a = a[a.regions == REGIONS]
    a["dev"] = a.mean_lp - a.groupby(["item", "year"]).mean_lp.transform("mean")
    a["inv_shops"] = 1 / a.shops
    return a


def twoway(y, X, region, year):
    """OLS of y on the columns of X with region and year effects; errors clustered by region."""
    Z = np.column_stack([np.ones(len(y)), pd.get_dummies(region, drop_first=True, dtype=float), pd.get_dummies(year, drop_first=True, dtype=float)])
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    RX = X - Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
    inv = np.linalg.inv(RX.T @ RX)
    b = inv @ RX.T @ ry
    u = ry - RX @ b
    g = pd.factorize(region)[0]
    G = g.max() + 1
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, g, RX * u[:, None])
    V = inv @ S.T @ S @ inv * G / (G - 1) * (len(y) - 1) / (len(y) - Z.shape[1] - X.shape[1])
    se = np.sqrt(np.diag(V))
    return b, se, 2 * stats.t.sf(np.abs(b / se), G - 1)


def h9(d, use, rng):
    a = deviations(d)
    a["abs_dev"] = a.dev.abs()
    g = a[a.group.isin(["heavy", "comparison"])].groupby(["region", "year", "group"]).agg(gap=("abs_dev", "mean"), inv=("inv_shops", "mean")).unstack()
    t = pd.DataFrame({"gap_diff": g[("gap", "heavy")] - g[("gap", "comparison")], "inv_diff": g[("inv", "heavy")] - g[("inv", "comparison")],
                      "gap_heavy": g[("gap", "heavy")], "gap_food": g[("gap", "comparison")]}).reset_index()
    t = t.merge(use[["region", "year", "buy_filled", "income"]], on=["region", "year"]).sort_values(["region", "year"]).reset_index(drop=True)
    t["buy10"] = t.buy_filled / 10
    y = t.gap_diff.to_numpy()
    out = []
    b, se, p = twoway(y, t[["buy10"]].to_numpy(), t.region, t.year)
    wide = t.pivot(index="region", columns="year", values="buy10")
    regions = wide.index.to_numpy()
    ri = pd.factorize(t.region, sort=True)[0]
    yi = pd.factorize(t.year, sort=True)[0]
    W = wide.to_numpy()
    plant = -0.1 * t.gap_heavy.mean()
    draws, alarms, hits = np.empty(N_PERM), 0, 0
    for i in range(N_PERM):
        x = W[rng.permutation(len(regions))][ri, yi]
        if i < N_TRIAL:
            bb, _, pp = twoway(y, x[:, None], t.region, t.year)
            alarms += pp[0] < .05
            hits += twoway(y + plant * (x - x.mean()), x[:, None], t.region, t.year)[2][0] < .05
        else:
            bb = twoway_b(y, x, t.region, t.year)
        draws[i] = bb if np.isscalar(bb) else bb[0]
    out.append({"check": "as designed", "b": b[0], "se": se[0], "p": p[0], "p_shuffled": float((np.abs(draws) >= abs(b[0])).mean()),
                "false_alarm_rate": alarms / N_TRIAL, "detection_rate_planted": hits / N_TRIAL, "planted": plant, "rows": len(t)})
    b2, se2, p2 = twoway(y, t[["buy10", "inv_diff"]].to_numpy(), t.region, t.year)
    out.append({"check": "bracket: difference in 1/shops held fixed", "b": b2[0], "se": se2[0], "p": p2[0], "rows": len(t)})
    for col, label in [("gap_heavy", "online-heavy goods alone"), ("gap_food", "food alone")]:
        b3, se3, p3 = twoway(t[col].to_numpy(), t[["buy10"]].to_numpy(), t.region, t.year)
        out.append({"check": label, "b": b3[0], "se": se3[0], "p": p3[0], "rows": len(t)})
    t.to_csv(ART / "uk_region_years.csv", index=False, float_format="%.5g")
    return pd.DataFrame(out)


_cache = {}


def twoway_b(y, x, region, year):
    """Coefficient only, for the shuffles (the effects' projection is computed once)."""
    key = id(region)
    if key not in _cache:
        Z = np.column_stack([np.ones(len(y)), pd.get_dummies(region, drop_first=True, dtype=float), pd.get_dummies(year, drop_first=True, dtype=float)])
        _cache[key] = (Z, np.linalg.pinv(Z))
    Z, P = _cache[key]
    ry, rx = y - Z @ (P @ y), x - Z @ (P @ x)
    return float(rx @ ry / (rx @ rx))


def h10(d, use, rng):
    a = deviations(d).merge(use[["region", "year", "income"]], on=["region", "year"])
    a["x"] = np.log(a.income) - np.log(a.income).groupby([a.item, a.year]).transform("mean")

    def slopes(q):
        return q.groupby("group").apply(lambda g: float((g.x * g.dev).sum() / (g.x ** 2).sum()), include_groups=False)

    obs = slopes(a)
    stat = obs["heavy"] - obs["services"]
    inc = use[use.year.isin(YEARS)].pivot(index="region", columns="year", values="income")
    regions = inc.index.to_numpy()
    ri = pd.Series(range(len(regions)), index=regions)[a.region].to_numpy()
    yi = (a.year - 2010).to_numpy()
    L = np.log(inc.to_numpy())
    draws = np.empty(N_PERM)
    dev, grp = a.dev.to_numpy(), a.group.to_numpy()
    cell = pd.factorize(a.item.astype(str) + "_" + a.year.astype(str))[0]
    counts = np.bincount(cell)
    masks = {g: grp == g for g in ("heavy", "services", "comparison")}
    extra = {"heavy_minus_food": np.empty(N_PERM)}
    for i in range(N_PERM):
        x = L[rng.permutation(len(regions))][ri, yi]
        x = x - (np.bincount(cell, weights=x) / counts)[cell]
        s = {g: (x[m] * dev[m]).sum() / (x[m] ** 2).sum() for g, m in masks.items()}
        draws[i] = s["heavy"] - s["services"]
        extra["heavy_minus_food"][i] = s["heavy"] - s["comparison"]
    rows = [{"quantity": "slope, online-heavy goods", "value": obs["heavy"]}, {"quantity": "slope, food", "value": obs["comparison"]},
            {"quantity": "slope, services", "value": obs["services"]},
            {"quantity": "H10 online-heavy minus services", "value": stat, "p_shuffled": float((np.abs(draws) >= abs(stat)).mean())},
            {"quantity": "online-heavy minus food (description)", "value": obs["heavy"] - obs["comparison"],
             "p_shuffled": float((np.abs(extra["heavy_minus_food"]) >= abs(obs["heavy"] - obs["comparison"])).mean())}]
    for label, yrs in [("2010-2012", (2010, 2012)), ("2017-2019", (2017, 2019))]:
        s = slopes(a[a.year.between(*yrs)])
        for g, name in [("heavy", "online-heavy goods"), ("comparison", "food"), ("services", "services")]:
            rows.append({"quantity": f"slope, {name}, {label}", "value": s[g]})
    for kind in ("chain", "independent"):
        k = d[(d.shops_kind == kind)].assign(shops_kind="all")
        try:
            b = deviations(k).merge(use[["region", "year", "income"]], on=["region", "year"])
            b["x"] = np.log(b.income) - np.log(b.income).groupby([b.item, b.year]).transform("mean")
            s = slopes(b)
            for g, name in [("heavy", "online-heavy goods"), ("comparison", "food"), ("services", "services")]:
                rows.append({"quantity": f"slope, {name}, {kind}s only", "value": s.get(g, np.nan)})
        except Exception:
            pass
    london = a[a.region == "UKI"].groupby("group").dev.mean()
    for g, name in [("heavy", "online-heavy goods"), ("comparison", "food"), ("services", "services")]:
        rows.append({"quantity": f"London against the mean of regions, log points, {name}", "value": london[g]})
    return pd.DataFrame(rows), stat, float((np.abs(draws) >= abs(stat)).mean())


def main():
    rng = np.random.default_rng(2026)
    d = pd.read_csv(PRO / "uk_region_items.csv")
    use = pd.read_csv(PRO / "uk_region_online.csv")
    t8, by, r8 = h8(d, rng)
    t8.to_csv(ART / "h8_tests.csv", index=False, float_format="%.5g")
    by.to_csv(ART / "uk_spread_by_year.csv", index=False, float_format="%.5g")
    t9 = h9(d, use, rng)
    t9.to_csv(ART / "h9_tests.csv", index=False, float_format="%.5g")
    t10, s10, p10 = h10(d, use, rng)
    t10.to_csv(ART / "h10_tests.csv", index=False, float_format="%.5g")

    old = pd.read_csv(ART / "headline_tests_all.csv")[["claim", "expected", "b", "p", "b_other_end_of_bracket"]]
    new = pd.DataFrame([
        {"claim": "H8 spread of shop prices across UK regions fell more for online-heavy goods than for food", "expected": "negative",
         "b": r8["b"], "p": r8["p_shuffled"], "b_other_end_of_bracket": np.nan},
        {"claim": "H9 online-heavy goods sit closer to the national price where more people buy online (UK regions)", "expected": "negative",
         "b": t9.b[0], "p": t9.p_shuffled[0], "b_other_end_of_bracket": t9.b[1]},
        {"claim": "H10 prices of online-heavy goods follow regional income less than prices of services (UK)", "expected": "negative",
         "b": s10, "p": p10, "b_other_end_of_bracket": np.nan}])
    allt = pd.concat([old, new], ignore_index=True)
    allt["p_adjusted"] = multipletests(allt.p, method="fdr_bh")[1]
    allt["p_any_dependence"] = multipletests(allt.p, method="fdr_by")[1]
    sign = np.where(allt.expected == "negative", -1, 1)
    allt["sign_as_expected_at_both_ends"] = (sign * allt.b > 0) & ((sign * allt.b_other_end_of_bracket > 0) | allt.b_other_end_of_bracket.isna())
    allt.to_csv(ART / "headline_tests_combined.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 250)
    print(t8.round(5).to_string()); print(t9.round(5).to_string()); print(t10.round(4).to_string()); print(allt.round(4).to_string())


if __name__ == "__main__":
    main()
