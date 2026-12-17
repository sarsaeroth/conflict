"""Drafting step 23: which countries do the foreign recruits of the Russian army come from? Design in conflict-zdj.5.19, fixed before the counts were joined; method tried out in step 22."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bands as B

T = importlib.import_module("22_origin_trial")
ROOT = Path(__file__).resolve().parents[1]
RAW, ART, N_NOISE = ROOT / "data/raw/handcoded_foreigners", ROOT / "artifacts", 4_999
CLASS = {"none": (0, 0), "1-99": (1, 99), "100-499": (100, 499), "500-999": (500, 999), "1000+": (1000, np.inf)}


def data() -> pd.DataFrame:
    d, b = T.predictors(), pd.read_csv(RAW / "country_bands.csv").dropna(subset=["iso3"]).set_index("iso3").recruits
    d["recruits"] = d.iso3.map(b).fillna("none")
    d["lo"], d["hi"] = d.recruits.map(lambda k: float(CLASS[k][0])), d.recruits.map(lambda k: float(CLASS[k][1]))
    print("on the recruit page but not in the sample:", sorted(set(b.index) - set(d.iso3)))
    return d


def run(d: pd.DataFrame, claim: str, cols: list[str], label: str, seed: int, lo=None, hi=None, extra=None) -> dict:
    """Coefficient with a standard error from the expected information, and the p-value against made-up variables."""
    lo, hi = d.lo.to_numpy() if lo is None else lo, d.hi.to_numpy() if hi is None else hi
    x = d[T.CLAIMS.get(claim, claim)].to_numpy(float)
    Z = T.design(d, [c for c in cols if c != T.CLAIMS.get(claim, claim) and d[c].nunique() > 1])
    if extra is not None:
        Z = np.c_[Z, extra]
    X = np.c_[Z, x - x.mean()]
    b, a, ll, _ = B.fit(X, lo, hi)
    V = np.linalg.inv(X.T @ (X * B.info(X @ b, a)[:, None]))
    r = B.score_test(x, Z, lo, hi, B.kilometres(d.lat.to_numpy(), d.lon.to_numpy()), N_NOISE, np.random.default_rng([2026, seed]))
    return {"check": label, "claim": claim, "countries": len(d), "coefficient": b[-1], "se": V[-1, -1] ** 0.5, "z": r["z"], "p": r["p"], "cluster_share": r["cluster_share"], "cluster_km": r["cluster_km"], "alpha": a}


def holm(p: pd.Series) -> pd.Series:
    o = p.sort_values()
    return (o * np.arange(len(o), 0, -1)).cummax().clip(upper=1).reindex(p.index)


def main() -> None:
    d = data()
    print(pd.crosstab(d.recruits, d.soviet))
    rows = [run(T.sample(d, c), c, T.columns(c), "main", i) for i, c in enumerate(T.CLAIMS)]
    main_ = pd.DataFrame(rows)
    main_["p_holm"] = holm(main_.p)
    main_.round(4).to_csv(ART / "origins_tests.csv", index=False)
    print(main_.round(3).to_string(index=False))

    exact = pd.read_csv(ART / "foreign_countries.csv").dropna(subset=["latest_count"]).set_index("iso3")
    out = []
    for i, c in enumerate(T.CLAIMS):
        s, cols = T.sample(d, c), T.columns(c)
        dummies = pd.get_dummies(s.region.replace({"North America": "Europe & Central Asia"}), drop_first=True).to_numpy(float)
        out.append(run(s, c, cols, "World Bank regions added", 100 + i, extra=dummies - dummies.mean(0)))
        n = s.iso3.map(exact.latest_count).where(s.iso3.map(exact.latest_count).between(s.lo, s.hi)).to_numpy(float)
        lo, hi = np.where(np.isnan(n), s.lo, n), np.where(np.isnan(n), s.hi, n)
        out.append(run(s, c, cols, f"exact counts where known and inside the class ({int((~np.isnan(n)).sum())})", 200 + i, lo, hi))
        out.append(run(s, c, [k for k in cols if k != "unlisted"], "without the indicator for unlisted migrants", 300 + i))
        for j, g in enumerate(sorted(s.region.unique())):
            if s.region.eq(g).sum() > 5:
                out.append(run(s[s.region.ne(g)].reset_index(drop=True), c, cols, f"without {g}", 1000 + 10 * i + j))
        X = np.c_[T.design(s, [k for k in cols if k != T.CLAIMS[c]]), s[T.CLAIMS[c]]]
        for lab, keep in (("least squares on the log of the class midpoint", np.ones(len(s), bool)), ("the same, countries with recruits only", s.lo.gt(0).to_numpy())):
            mid = np.where(s.hi.eq(0), 0, np.where(np.isinf(s.hi), 2000, (s.lo + s.hi.replace(np.inf, 0)) / 2))
            y, A = np.log1p(mid)[keep], X[keep]
            b = np.linalg.lstsq(A, y, rcond=None)[0]
            u, I = y - A @ b, np.linalg.inv(A.T @ A)
            se = (I @ (A.T @ (A * (u ** 2)[:, None])) @ I)[-1, -1] ** 0.5
            out.append({"check": lab, "claim": c, "countries": int(keep.sum()), "coefficient": b[-1], "se": se, "z": b[-1] / se})
    s = T.sample(d, "income").copy()
    s["income_squared"] = (s.log_income - s.log_income.mean()) ** 2
    r = run(s, "income_squared", T.columns("income") + ["income_squared"], "income squared added", 900)
    X = T.design(s, T.columns("income") + ["income_squared"])
    b = B.fit(X, s.lo.to_numpy(), s.hi.to_numpy())[0]
    k = T.columns("income").index("log_income") + 1
    r["peak_income"] = float(np.exp(s.log_income.mean() - b[k] / (2 * b[-1])))
    out.append(r)
    checks = pd.DataFrame(out)
    checks.round(4).to_csv(ART / "origins_checks.csv", index=False)
    print(checks.round(3).to_string(index=False))

    s = T.sample(d, "income").copy()
    s["third"] = pd.qcut(s.income, 3, labels=["poorest third", "middle third", "richest third"])
    t = pd.crosstab(s.third, s.recruits).reindex(columns=list(CLASS), fill_value=0)
    t.insert(0, "median_income", s.groupby("third", observed=True).income.median().round(0))
    t.to_csv(ART / "origins_by_income.csv")
    print(t)

    # Added after the results were seen: is the visa result about Latin America, where nearly every country is visa-free?
    s = T.sample(d, "visa").copy()
    s["latin"] = s.region.eq("Latin America & Caribbean").astype(float)
    late = [run(s, "visa", T.columns("visa") + ["latin"], "Latin America as its own group", 2000), run(s, "latin", T.columns("visa") + ["latin"], "Latin America, visa-free entry held fixed", 2001),
            run(s[s.population > 2e6].reset_index(drop=True), "visa", T.columns("visa"), "countries over two million people", 2002),
            run(s[s.population > 2e6].reset_index(drop=True), "income", T.columns("income"), "countries over two million people", 2003)]
    late = pd.DataFrame(late)
    late.round(4).to_csv(ART / "origins_added_checks.csv", index=False)
    print(late.round(3).to_string(index=False))
    v = pd.crosstab([s.latin.map({1.0: "Latin America", 0.0: "elsewhere"}), s.visa_free.map({1: "visa-free", 0: "visa needed"})], s.recruits).reindex(columns=list(CLASS), fill_value=0)
    v.to_csv(ART / "origins_by_visa.csv")
    print(v)
    print("none identified:", s.country[s.lo.eq(0) & s.hi.eq(0)].tolist())


if __name__ == "__main__":
    main()
