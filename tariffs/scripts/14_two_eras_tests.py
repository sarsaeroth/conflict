"""Were UK prices already alike across regions before online buying existed? 1988-1995 against 2010-2019.

Tests H11 to H13 as fixed in conflict-zdj.14.6 before any early price was analysed; writes headline_tests_fourteen.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
PRO = ROOT / "data" / "processed"
N_PERM = 10_000
N_SHUFFLE = 20
MIN_SELLERS = 5
EARLY, LATE = "1988-1995", "2010-2019"
NAMES = {"heavy": "goods bought online", "comparison": "food", "services": "services"}


def spread(s, rng):
    """Per item and year priced by enough sellers in all 12 regions: spread of regional mean prices, and the same by chance."""
    rows, cells = [], []
    for (era, year, item, group), q in s.groupby(["era", "year", "item", "group"], sort=True):
        reg, idx = np.unique(q.region.to_numpy(), return_inverse=True)
        n = np.bincount(idx)
        if len(reg) < 12 or n.min() < MIN_SELLERS:
            continue
        lp = q.lp.to_numpy()
        means = np.bincount(idx, weights=lp) / n
        chance = np.mean([np.var(np.bincount(rng.permutation(idx), weights=lp) / n, ddof=1) for _ in range(N_SHUFFLE)])
        rows.append({"era": era, "year": year, "item": item, "group": group, "raw": np.var(means, ddof=1), "chance": chance,
                     "sellers": n.mean(), "chain_share": q.chain.mean()})
        cells.append(pd.DataFrame({"era": era, "year": year, "item": item, "group": group, "region": reg, "dev": means - means.mean()}))
    return pd.DataFrame(rows), pd.concat(cells, ignore_index=True)


def ratios(t, rng):
    """R = spread over chance by era and kind, with a bootstrap over items; then the two designed contrasts."""
    per = t.groupby(["group", "item", "era"])[["raw", "chance"]].sum().unstack("era").fillna(0.0)
    out, boot = [], {}
    for g in NAMES:
        a = per.loc[g].to_numpy()                       # columns: raw early, raw late, chance early, chance late
        draws = rng.integers(0, len(a), size=(N_PERM, len(a)))
        sums = a[draws].sum(axis=1)
        boot[g] = np.log(sums[:, :2] / sums[:, 2:])
        tot = a.sum(axis=0)
        for j, era in enumerate([EARLY, LATE]):
            lo, hi = np.exp(np.percentile(boot[g][:, j], [2.5, 97.5]))
            out.append({"kind": NAMES[g], "era": era, "ratio": tot[j] / tot[2 + j], "low": lo, "high": hi,
                        "items": int((a[:, 2 + j] > 0).sum()),
                        "sd_beyond_chance": np.sqrt(max(tot[j] - tot[2 + j], 0) / t[(t.group == g) & (t.era == era)].shape[0])})

    def test(d, obs):
        return {"b": obs, "low": np.percentile(d, 2.5), "high": np.percentile(d, 97.5), "p": max(1 / N_PERM, min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))}      # never below one in the number of draws

    point = {(r["kind"], r["era"]): np.log(r["ratio"]) for r in out}
    fall = {g: point[(NAMES[g], EARLY)] - point[(NAMES[g], LATE)] for g in NAMES}
    h11 = test(boot["heavy"][:, 0] - boot["heavy"][:, 1], fall["heavy"])
    h12 = test((boot["heavy"][:, 0] - boot["heavy"][:, 1]) - (boot["comparison"][:, 0] - boot["comparison"][:, 1]), fall["heavy"] - fall["comparison"])
    return pd.DataFrame(out), h11, h12


def slopes(c, inc, rng):
    c = c.merge(inc, on="region")
    c["x"] = np.where(c.era == EARLY, np.log(c.income_1997_99), np.log(c.income_2010_19))
    regions = sorted(inc.region)
    ri = pd.Series(range(12), index=regions)[c.region].to_numpy()
    early = (c.era == EARLY).to_numpy()
    L = np.log(inc.set_index("region").loc[regions, ["income_1997_99", "income_2010_19"]].to_numpy())
    L = L - L.mean(axis=0)
    dev = c.dev.to_numpy()
    masks = {(g, e): (c.group.to_numpy() == g) & (early == (e == EARLY)) for g in NAMES for e in (EARLY, LATE)}

    def stat(perm):
        x = np.where(early, L[perm, 0][ri], L[perm, 1][ri])
        s = {k: (x[m] * dev[m]).sum() / (x[m] ** 2).sum() for k, m in masks.items()}
        return s, (s[("heavy", EARLY)] - s[("heavy", LATE)]) - (s[("services", EARLY)] - s[("services", LATE)])

    s, obs = stat(np.arange(12))
    draws = np.array([stat(rng.permutation(12))[1] for _ in range(N_PERM)])
    table = pd.DataFrame([{"kind": NAMES[g], "era": e, "slope": v} for (g, e), v in s.items()])
    london = c[c.region == "UKI"].groupby(["group", "era"]).dev.mean()
    table["london_premium"] = [london[(g, e)] for (g, e) in s]
    return table, {"b": obs, "p": float((np.abs(draws) >= abs(obs)).mean())}


def main():
    rng = np.random.default_rng(2026)
    s = pd.read_parquet(PRO / "uk_sellers.parquet")
    inc = pd.read_csv(PRO / "uk_income_two_eras.csv")
    t, cells = spread(s, rng)
    table, h11, h12 = ratios(t, rng)
    sl, h13 = slopes(cells, inc, rng)
    table = table.merge(sl, on=["kind", "era"])
    share = s.assign(kind=s.group.map(NAMES)).groupby(["kind", "era"]).chain.mean().rename("chain_share_of_sellers").reset_index()
    table = table.merge(share, on=["kind", "era"])
    table.to_csv(ART / "two_eras.csv", index=False, float_format="%.5g")

    checks = []
    both = set(t[t.era == EARLY].item) & set(t[t.era == LATE].item)
    for label, sub in [("items priced in both eras only", s[s.item.isin(both)]), ("chains only", s[s.chain]), ("independent sellers only", s[~s.chain])]:
        tt, _ = spread(sub, rng) if label != "items priced in both eras only" else (t[t.item.isin(both)], None)
        try:
            r, a, b = ratios(tt, rng)
            checks.append(r.assign(check=label, h11_b=a["b"], h11_p=a["p"], h12_b=b["b"], h12_p=b["p"]))
        except Exception as e:
            print(label, "not computed:", e)
    pd.concat(checks).to_csv(ART / "two_eras_checks.csv", index=False, float_format="%.5g")
    by = t.groupby(["group", "year"]).agg(items=("item", "nunique"), raw=("raw", "mean"), chance=("chance", "mean"), sellers=("sellers", "mean"),
                                          chain_share=("chain_share", "mean")).reset_index()
    by["ratio"] = by.raw / by.chance
    by["kind"] = by.group.map(NAMES)
    by.to_csv(ART / "two_eras_by_year.csv", index=False, float_format="%.5g")

    old = pd.read_csv(ART / "headline_tests_combined.csv")[["claim", "expected", "b", "p", "b_other_end_of_bracket"]]
    new = pd.DataFrame([
        {"claim": "H11 goods bought online differed more across UK regions in 1988-95 than in 2010-19", "expected": "positive", "b": h11["b"], "p": h11["p"]},
        {"claim": "H12 that fall was larger than for food", "expected": "positive", "b": h12["b"], "p": h12["p"]},
        {"claim": "H13 the income slope of goods bought online fell between the eras by more than that of services", "expected": "positive",
         "b": h13["b"], "p": h13["p"]}])
    allt = pd.concat([old, new], ignore_index=True)
    allt["p_adjusted"] = multipletests(allt.p, method="fdr_bh")[1]
    allt["p_any_dependence"] = multipletests(allt.p, method="fdr_by")[1]
    sign = np.where(allt.expected == "negative", -1, 1)
    allt["sign_as_expected_at_both_ends"] = (sign * allt.b > 0) & ((sign * allt.b_other_end_of_bracket > 0) | allt.b_other_end_of_bracket.isna())
    allt.to_csv(ART / "headline_tests_fourteen.csv", index=False, float_format="%.5g")
    pd.DataFrame([{"test": "H11", **h11}, {"test": "H12", **h12}, {"test": "H13", **h13}]).to_csv(ART / "two_eras_tests.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 250)
    print(table.round(3).to_string()); print(h11, h12, h13); print(pd.concat(checks).round(3).to_string()); print(by.round(4).to_string())
    print(allt.round(4).to_string())


if __name__ == "__main__":
    main()
