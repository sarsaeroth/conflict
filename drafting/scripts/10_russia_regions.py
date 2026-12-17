"""Drafting step 10: who inside Russia bears the dying. Deaths per man by region against poverty and ethnicity, by phase of recruitment.

Design fixed in conflict-zdj.5.24 before any of these relationships was looked at.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
RAW, ART, OUT = ROOT / "data" / "raw", ROOT / "artifacts", ROOT / "data" / "processed"
N_PERM = 10_000
START = pd.Timestamp("2022-02-24")
PHASES = {"1 professional army": ("2022-02-24", "2022-09-30"), "2 mobilised and prisoners": ("2022-10-01", "2023-06-30"),
          "3 contracts": ("2023-07-01", "2024-07-31"), "4 large bonuses": ("2024-08-01", "2025-12-31")}
MAIN = ["poor", "nonrus"]


def excess() -> pd.DataFrame:
    """Male deaths at 15-49 in 2022 and 2023 above what women's deaths and the 2015-19 male/female ratio predict."""
    d = pd.read_csv(RAW / "russia_mortality" / "deaths-by-age-gender-region-year-1990-2023.csv.gz")
    d = d[d.Age.isin([f"{a}-{a + 4} лет" for a in range(15, 50, 5)]) & d.Year.ge(2015)]
    if d.Age.nunique() != 7:
        raise SystemExit("an age group is missing from the mortality file")
    t = d.groupby(["Region", "Year", "Gender"]).Deaths.sum().unstack()
    ratio = (t.m / t.f).unstack()
    years = np.arange(2015, 2020)
    out = {}
    for region, r in ratio.iterrows():
        trend, flat = np.polyfit(years, r[years], 1), r[years].mean()
        women, men = t.f.loc[region], t.m.loc[region]
        out[region] = (sum(men[y] - np.polyval(trend, y) * women[y] for y in (2022, 2023)), sum(men[y] - flat * women[y] for y in (2022, 2023)))
    return pd.DataFrame(out, index=["excess", "excess_flat"]).T


def table() -> pd.DataFrame:
    t = pd.read_csv(RAW / "handcoded_russia" / "regions.csv")
    r = pd.read_csv(RAW / "russia_regions" / "regionCharacteristics.csv").set_index("regNameISO")
    men = pd.read_csv(RAW / "russia_regions" / "census2021_nMen16-615.csv").set_index("regNameISO")
    eth = pd.read_csv(RAW / "russia_regions" / "census_2010_ethn.csv").set_index("regNameISO")
    t["men"] = t.code.map(men.nMen16_615_2021)
    t["bess_deaths"] = t.code.map(men.regNameEng).map(pd.read_csv(RAW / "russia_regions" / "deaths_to_april_2023.csv").set_index("region").deaths)
    t["poor"], t["income"] = t.code.map(r.percBelowSubsistence), t.code.map(r.meanIncome)
    t["nonrus"], t["nonrus_all"] = 100 - t.code.map(eth.percRus_8_32), 100 - t.code.map(eth.percRus)
    t = t.join(excess(), on="mortality_name")
    d = pd.read_csv(RAW / "russia_losses" / "region_kind_day.csv")
    d["date"] = START + pd.to_timedelta(d.day, unit="D")
    for p, (a, b) in PHASES.items():
        t[f"p{p[0]}"] = t.mediazona_name.map(d[d.date.between(a, b)].groupby("mediazona_name").deaths.sum()).fillna(0)
    d = d[d.date.le("2025-12-31")]
    t["deaths"] = t.mediazona_name.map(d.groupby("mediazona_name").deaths.sum())
    t["deaths_2022_23"] = t.mediazona_name.map(d[d.date.le("2023-12-31")].groupby("mediazona_name").deaths.sum())
    for k in ("volunteers", "mobilised", "prisoners"):
        t[k] = t.mediazona_name.map(d[d.kind.eq(k)].groupby("mediazona_name").deaths.sum()).fillna(0)
    if t.drop(columns=["region"]).isna().any(axis=None) or len(t) != 83:
        raise SystemExit("a region did not match")
    t.to_csv(OUT / "russia_regions.csv", index=False)  # git-ignored: holds columns from a source without a licence
    return t


def perm_p(y: np.ndarray, x: np.ndarray, others: np.ndarray, rng: np.random.Generator) -> float:
    """Freedman-Lane: shuffle what the other variables leave over, refit, compare the t value."""
    X, Z = np.column_stack([np.ones(len(y)), x, others]), np.column_stack([np.ones(len(y)), others])
    inv = np.linalg.inv(X.T @ X)
    fit = Z @ np.linalg.lstsq(Z, y, rcond=None)[0]

    def t(Y: np.ndarray) -> np.ndarray:
        b = inv @ X.T @ Y
        s = ((Y - X @ b) ** 2).sum(0) / (len(Y) - X.shape[1])
        return b[1] / np.sqrt(s * inv[1, 1])
    draws = np.column_stack([fit + rng.permutation(y - fit) for _ in range(N_PERM)])
    return float((1 + (np.abs(t(draws)) >= abs(t(y[:, None])[0]) - 1e-12).sum()) / (N_PERM + 1))


def fit(t: pd.DataFrame, y: pd.Series, what: str, controls: pd.DataFrame | None = None, count: str | None = None) -> list[dict]:
    """Both shares together. Coefficients are per ten percentage points; on a log outcome, exp(b) is the ratio of rates."""
    rng = np.random.default_rng(2026)
    X = t[MAIN] / 10
    if controls is not None:
        X = X.join(controls)
    X = X.astype(float)
    m = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HC3")
    po = sm.GLM(t[count], sm.add_constant(X), family=sm.families.Poisson(), exposure=t.men).fit(cov_type="HC3") if count else None
    rows = []
    for v in MAIN:
        p = perm_p(y.to_numpy(float), X[v].to_numpy(), X.drop(columns=v).to_numpy(), rng)
        lo, hi = m.conf_int().loc[v]
        rows.append({"model": what, "share": v, "n": len(t), "b": m.params[v], "lo": lo, "hi": hi, "p_hc3": m.pvalues[v], "p_perm": p, "p": max(p, m.pvalues[v]),
                     "poisson_b": po.params[v] if count else np.nan, "poisson_p": po.pvalues[v] if count else np.nan, "r2": m.rsquared})
    return rows


def gini(deaths: pd.Series, men: pd.Series) -> float:
    o = (deaths / men).sort_values().index
    d, m = np.r_[0, deaths[o].cumsum() / deaths.sum()], np.r_[0, men[o].cumsum() / men.sum()]
    return float(1 - np.sum(np.diff(m) * (d[1:] + d[:-1])))


def main() -> None:
    t = table()
    rate = {c: np.log(t[c] / t.men * 1e5) for c in ("deaths", "p1", "p2", "p3", "p4")}
    if t[["p1", "p2", "p3", "p4"]].eq(0).any(axis=None):
        raise SystemExit("a region has no deaths in some phase")

    # R0: Bessudnov's table 3, third column
    m = sm.OLS(t.bess_deaths / t.men * 1e5, sm.add_constant(t[["poor", "nonrus_all"]])).fit()
    pd.DataFrame([{"share": v, "ours": m.params[v], "published": b} for v, b in (("poor", 2.60051), ("nonrus_all", -0.01555))]).round(5).to_csv(ART / "russia_replication.csv", index=False)

    # R1: how unequal
    g = [{"phase": p, "from": a, "to": b, "deaths": int(t[f"p{p[0]}"].sum()), "gini": gini(t[f"p{p[0]}"], t.men),
          "capitals_rate": t[t.code.isin(["MOW", "SPE"])][f"p{p[0]}"].sum() / t[t.code.isin(["MOW", "SPE"])].men.sum() * 1e5,
          "other_rate": t[~t.code.isin(["MOW", "SPE"])][f"p{p[0]}"].sum() / t[~t.code.isin(["MOW", "SPE"])].men.sum() * 1e5} for p, (a, b) in PHASES.items()]
    pd.DataFrame(g).round(4).to_csv(ART / "russia_inequality.csv", index=False)

    # R2, R3, R4, and the checks
    rows = fit(t, rate["deaths"], "all phases", count="deaths")
    for p in PHASES:
        rows += fit(t, rate[f"p{p[0]}"], f"phase {p}", count=f"p{p[0]}")
    rows += fit(t, rate["p4"] - rate["p1"], "change, phase 4 against phase 1")
    fd = pd.get_dummies(t.federal_district, drop_first=True)
    rows += fit(t, rate["deaths"], "check: federal district held fixed", fd, "deaths")
    s = t[t.federal_district.ne("North Caucasus")]
    rows += fit(s, rate["deaths"][s.index], "check: without the North Caucasus", count="deaths")
    rows += fit(t, rate["deaths"], "check: distance from Moscow held fixed", np.log1p(t[["km_to_moscow"]]), "deaths")
    s = t[~t.code.isin(["MOW", "SPE"])]
    rows += fit(s, rate["deaths"][s.index], "check: without Moscow and St Petersburg", count="deaths")
    for k in ("volunteers", "mobilised", "prisoners"):
        s = t[t[k].gt(0)]
        rows += fit(s, np.log(s[k] / s.men * 1e5), f"kind: {k}", count=k)
    # R6: official excess deaths as the outcome, and coverage
    per = lambda c: t[c] / t.men * 1e5
    rows += fit(t, per("deaths_2022_23"), "2022-23, documented deaths per 100,000")
    rows += fit(t, per("excess"), "2022-23, excess male deaths per 100,000")
    rows += fit(t, per("excess_flat"), "2022-23, excess male deaths per 100,000, flat baseline")
    s = t[t.excess.gt(0)]
    rows += fit(s, np.log(s.deaths_2022_23 / s.excess), "coverage: log documented over excess")
    res = pd.DataFrame(rows)
    res.round(4).to_csv(ART / "russia_tests.csv", index=False)

    # R5: the two capitals against every other pair of regions
    X = sm.add_constant(pd.DataFrame({"poor": t.poor, "nonrus": t.nonrus, "income": np.log(t.income)}))
    def gap(pair: tuple[int, int]) -> float:
        d = pd.Series(0., index=t.index)
        d.loc[list(pair)] = 1
        return float(np.linalg.lstsq(np.column_stack([X, d]), rate["deaths"], rcond=None)[0][-1])
    cap = gap(tuple(t.index[t.code.isin(["MOW", "SPE"])]))
    others = np.array([gap(c) for c in combinations(t.index, 2)])
    p5 = float((np.abs(others) >= abs(cap) - 1e-12).mean())
    pd.DataFrame([{"test": "Moscow and St Petersburg against what poverty, ethnicity and income predict", "log_gap": cap, "ratio": np.exp(cap), "p": p5, "pairs": len(others)}]).round(5).to_csv(ART / "russia_capitals.csv", index=False)

    # Added after the results were seen: are deaths in the North Caucasus missed, and does one region carry the poverty result?
    extra, rng = [], np.random.default_rng(2026)
    cauc = t.federal_district.eq("North Caucasus").to_numpy()
    for c in ("excess", "excess_flat"):
        e, d = t[c].to_numpy(), t.deaths_2022_23.to_numpy()
        share = lambda k: d[k].sum() / e[k].sum()
        real = share(cauc) - share(~cauc)
        fake = np.array([share(k) - share(~k) for k in (rng.permutation(cauc) for _ in range(N_PERM))])
        extra.append({"check": f"documented over excess deaths 2022-23 ({c}), North Caucasus against the rest", "low": share(cauc), "high": share(~cauc), "p": (1 + (np.abs(fake) >= abs(real)).sum()) / (N_PERM + 1)})
    loo = [sm.OLS(rate["deaths"].drop(i), sm.add_constant(t[MAIN].drop(i) / 10)).fit(cov_type="HC3") for i in t.index]
    worst = int(np.argmax([m.params["poor"] for m in loo]))
    extra.append({"check": f"poverty, all phases, one region left out at a time (highest without {t.region[worst]})", "low": min(m.params["poor"] for m in loo), "high": max(m.params["poor"] for m in loo), "p": max(m.pvalues["poor"] for m in loo)})
    pd.DataFrame(extra).round(4).to_csv(ART / "russia_added_checks.csv", index=False)

    t["rate"] = t.deaths / t.men * 1e5
    t["excess_rate"], t["documented_rate_2022_23"] = per("excess"), per("deaths_2022_23")
    for i in "1234":
        t[f"rate_p{i}"] = t[f"p{i}"] / t.men * 1e5
    t.sort_values("rate", ascending=False)[["code", "region", "federal_district", "deaths", "rate", "rate_p1", "rate_p2", "rate_p3", "rate_p4", "documented_rate_2022_23", "excess_rate"]].round(1).to_csv(ART / "russia_rates.csv", index=False)
    r = np.corrcoef(t.documented_rate_2022_23, t.excess_rate)[0, 1]
    print(f"excess {t.excess.sum():,.0f}, flat {t.excess_flat.sum():,.0f}, documented {t.deaths_2022_23.sum():,.0f}, r {r:.2f}, negative {int(t.excess.le(0).sum())}")
    pd.DataFrame([{"excess": t.excess.sum(), "excess_flat": t.excess_flat.sum(), "documented": t.deaths_2022_23.sum(), "r_across_regions": r, "regions_negative": int(t.excess.le(0).sum())}]).round(3).to_csv(ART / "russia_coverage.csv", index=False)


if __name__ == "__main__":
    main()
