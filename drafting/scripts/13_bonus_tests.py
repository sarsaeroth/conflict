"""Drafting step 13: do signing bonuses bring in recruits? Design and pass mark fixed in conflict-zdj.5.10 before payments were joined to deaths.

Signings by region are not public. Deaths of volunteers by home region stand in for them, with a lag of two to seven months.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, ART = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "artifacts"
N_PERM = 10_000
MONTHS = pd.period_range("2023-05", "2025-12", freq="M")
CAUCASUS = ["DA", "IN", "CE", "SE", "KB", "KC"]


def load():
    r = pd.read_csv(OUT / "russia_regions.csv").set_index("code").sort_index()
    b = pd.read_csv(OUT / "russia_bonus_months.csv")
    b["month"] = pd.PeriodIndex(b.month, freq="M")
    b["total"] = b.regional_rubles + b.federal_rubles
    pay = np.log(b[b.month >= "2022-10"].pivot(index="code", columns="month", values="total")).loc[r.index]
    basis = b.pivot(index="code", columns="month", values="basis").loc[r.index]
    d = pd.read_csv(RAW / "russia_losses" / "region_kind_day.csv")
    d["month"] = (pd.Timestamp("2022-02-24") + pd.to_timedelta(d.day, unit="D")).dt.to_period("M")
    d["code"] = d.mediazona_name.map({v: k for k, v in r.mediazona_name.items()})
    every = pd.period_range("2022-03", "2026-11", freq="M")

    def count(*kinds):
        return d[d.kind.isin(kinds)].pivot_table(index="code", columns="month", values="deaths", aggfunc="sum").reindex(index=r.index, columns=every).fillna(0)
    y = {"volunteers": count("volunteers"), "mobilised and prisoners": count("mobilised", "prisoners"),
         "volunteers, unknown and motor rifle": count("volunteers", "no data", "motor rifle")}
    return r, pay, basis, y


def window(pay: pd.DataFrame, a: int, b: int, months=MONTHS) -> np.ndarray:
    """Mean payment over months t-b to t-a; negative numbers look ahead."""
    return np.stack([pay[[m - k for k in range(a, b + 1)]].mean(axis=1).to_numpy() for m in months], axis=1)


def null_fit(y: np.ndarray) -> np.ndarray:
    """With region and month effects only, the Poisson fit is the product of the margins."""
    return np.outer(y.sum(1), y.sum(0)) / y.sum()


def sweep(x: np.ndarray, w: np.ndarray, trend: bool = False) -> np.ndarray:
    """Take weighted region and month means (and region trends) out of x; x may carry leading axes."""
    x = x.copy()
    t = np.arange(x.shape[-1], dtype=float)
    tc = t - (w * t).sum(-1, keepdims=True) / w.sum(-1, keepdims=True)
    for _ in range(500 if trend else 60):
        old = x
        x = x - (w * x).sum(-1, keepdims=True) / w.sum(-1, keepdims=True)
        if trend:
            x = x - tc * (w * x * tc).sum(-1, keepdims=True) / (w * tc * tc).sum(-1, keepdims=True)
        x = x - (w * x).sum(-2, keepdims=True) / w.sum(-2, keepdims=True)
        if np.abs(x - old).max() < 1e-10:
            break
    return x


def ppml(y: np.ndarray, xs: list, trend: bool = False):
    """Poisson with region and month effects by reweighting; errors clustered by region."""
    keep = y.sum(1) > 0
    y, xs = y[keep], [x[keep] for x in xs]
    mu = np.maximum(null_fit(y), 1e-9)
    beta = np.zeros(len(xs))
    for _ in range(200):
        z = np.log(mu) + (y - mu) / mu
        zt, xt = sweep(z, mu, trend), [sweep(x, mu, trend) for x in xs]
        X = np.stack([x.ravel() for x in xt], 1)
        new = np.linalg.solve(X.T @ (X * mu.ravel()[:, None]), X.T @ (mu * zt).ravel()) if xs else beta
        e = zt.ravel() - (X @ new if xs else 0)
        mu = np.exp(np.clip(z - e.reshape(z.shape), -30, 30))
        done = np.abs(new - beta).max() < 1e-9 if xs else False
        beta = new
        if done:
            break
    else:
        raise SystemExit("the Poisson fit did not settle")
    inv = np.linalg.inv(X.T @ (X * mu.ravel()[:, None]))
    s = np.stack([((y - mu) * x).sum(1) for x in xt], 1)
    g = len(y)
    return beta, np.sqrt(np.diag(inv @ (s.T @ s) @ inv) * g / (g - 1))


def perm_p(y: np.ndarray, x: np.ndarray, rng) -> float:
    """Whole payment histories move between regions. One-step estimate from the fit without x, same formula for the real data and every draw."""
    keep = y.sum(1) > 0
    y, x = y[keep], x[keep]
    mu = null_fit(y)
    mu = np.maximum(mu, 1e-9)

    def step(xx):
        xt = sweep(xx, mu)
        return ((y - mu) * xt).sum((-1, -2)) / (mu * xt * xt).sum((-1, -2))
    real, hits = step(x), 0
    for _ in range(N_PERM // 500):
        draws = np.stack([rng.permutation(len(x)) for _ in range(500)])
        hits += int((np.abs(step(x[draws])) >= abs(real) - 1e-12).sum())
    return (hits + 1) / (N_PERM + 1)


def distance(r: pd.DataFrame) -> np.ndarray:
    la, lo = np.radians(r.capital_lat.to_numpy()), np.radians(r.capital_lon.to_numpy())
    h = np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))


def stacked(pay: pd.DataFrame, deaths: pd.DataFrame, rng):
    """Each big rise against regions that stood still: change in deaths, months 2-7 after against 5 before to 0."""
    rows = []
    for m in pd.period_range("2023-04", "2025-05", freq="M"):
        rise = pay[m] - pay[m - 1]
        up = rise.index[rise >= np.log(1.5)]
        span = pay[[m + k for k in range(-6, 8)]]
        still = span.index[(span.max(axis=1) - span.min(axis=1)) < np.log(1.1)]
        if not len(up) or not len(still):
            continue
        pre, post = deaths[[m + k for k in range(-5, 1)]].sum(axis=1), deaths[[m + k for k in range(2, 8)]].sum(axis=1)
        base = np.log(post[still].sum() / pre[still].sum())
        for c in up:
            rows.append((c, str(m), pay.loc[c, m] - pay.loc[c, m - 1], pre[c], post[c], len(still), np.log((post[c] + .5) / (pre[c] + .5)) - base))
    s = pd.DataFrame(rows, columns=["code", "month", "rise_log", "before", "after", "still", "effect"])
    w = 1 / (1 / (s.before + .5) + 1 / (s.after + .5))

    def mean(i):
        return (s.effect.to_numpy()[i] * w.to_numpy()[i]).sum() / w.to_numpy()[i].sum()
    codes = s.code.unique()
    where = {c: np.flatnonzero(s.code == c) for c in codes}
    boot = [mean(np.concatenate([where[c] for c in rng.choice(codes, len(codes))])) for _ in range(N_PERM)]
    return s, mean(np.arange(len(s))), np.percentile(boot, [2.5, 97.5]), 2 * min(np.mean(np.array(boot) <= 0), np.mean(np.array(boot) >= 0))


def main() -> None:
    rng = np.random.default_rng(2026)
    r, pay, basis, y = load()
    cut = {k: v[MONTHS].to_numpy() for k, v in y.items()}
    x = window(pay, 2, 7)
    lead = window(pay, -6, -1)
    near = distance(r)
    best = pd.DataFrame([pay.to_numpy()[(near[i] <= 1000) & (np.arange(83) != i)].max(axis=0) if ((near[i] <= 1000) & (np.arange(83) != i)).any()
                         else np.full(pay.shape[1], np.nan) for i in range(83)], index=pay.index, columns=pay.columns)
    rows = []

    def add(test, term, b, se, p=np.nan, n=83):
        rows.append((test, term, b, b - 1.96 * se, b + 1.96 * se, 2 * (1 - norm.cdf(abs(b / se))), p, n))
    v = cut["volunteers"]
    b, se = ppml(v, [x]); add("B2 own payment", "months 2-7 before", b[0], se[0], perm_p(v, x, rng)); smallest = 2.8 * se[0]
    z = cut["mobilised and prisoners"]
    b, se = ppml(z, [x]); add("placebo: mobilised and prisoners", "months 2-7 before", b[0], se[0], perm_p(z, x, rng))
    b, se = ppml(v, [x, lead]); add("B4 with later payments", "months 2-7 before", b[0], se[0]); add("B4 with later payments", "months 1-6 after", b[1], se[1])
    has = best.notna().all(axis=1).to_numpy()
    nb = window(best, 2, 7)
    b, se = ppml(v[has], [x[has], nb[has]]); add("B3 with neighbours", "own payment", b[0], se[0], n=has.sum()); add("B3 with neighbours", "best within 1,000 km", b[1], se[1], n=has.sum())
    for name, w in {"window 1-3": window(pay, 1, 3)}.items():
        b, se = ppml(v, [w]); add(name, "own payment", b[0], se[0])
    late = MONTHS >= "2023-10"
    b, se = ppml(v[:, late], [window(pay, 4, 12, MONTHS[late])]); add("window 4-12 (from October 2023)", "own payment", b[0], se[0])
    b, se = ppml(v, [x], trend=True); add("with region trends", "own payment", b[0], se[0])
    u = cut["volunteers, unknown and motor rifle"]
    b, se = ppml(u, [x]); add("volunteers, unknown and motor rifle", "own payment", b[0], se[0])
    dated = basis[pd.period_range("2024-07", "2025-12", freq="M")].isin(["brief", "nge", "flat"]).mean(axis=1).to_numpy() >= .8
    for name, k in {"without Moscow and St Petersburg": ~r.index.isin(["MOW", "SPE"]), "without the North Caucasus": ~r.index.isin(CAUCASUS),
                    "regions dated mostly by briefs": dated}.items():
        b, se = ppml(v[k], [x[k]]); add(name, "own payment", b[0], se[0], n=int(k.sum()))
    e = MONTHS <= "2025-06"
    b, se = ppml(v[:, e], [x[:, e]]); add("to June 2025", "own payment", b[0], se[0])
    t = pd.DataFrame(rows, columns=["test", "term", "elasticity", "low", "high", "p_clustered", "p_permutation", "regions"])
    s, eff, ci, p = stacked(pay, y["volunteers"], rng)
    t.loc[len(t)] = ["stacked events: change in log deaths after a rise of half or more", f"{len(s)} rises", eff, *ci, p, np.nan, s.code.nunique()]
    sp, effp, cip, pp = stacked(pay, y["mobilised and prisoners"], rng)
    t.loc[len(t)] = ["stacked events, placebo: mobilised and prisoners", f"{len(sp)} rises", effp, *cip, pp, np.nan, sp.code.nunique()]
    t.round(4).to_csv(ART / "russia_bonus_tests.csv", index=False)
    s.round(4).to_csv(ART / "russia_bonus_events.csv", index=False)
    print(t.round(3).to_string()); print(f"smallest effect seen four times in five: {smallest:.2f}; median rise in the events {s.rise_log.median():.2f} log points")

    a = pay[pd.period_range("2024-07", "2025-12", freq="M")].mean(axis=1).to_numpy()
    X = np.column_stack([np.ones(83), r.poor / 10, r.nonrus / 10, np.log(r.men)])
    fit, out = sm.OLS(a, X).fit(cov_type="HC3"), []
    for j, name in ((1, "poverty, per ten points"), (2, "non-Russian share, per ten points"), (3, "log men")):
        o = np.delete(X, j, 1)
        h = o @ np.linalg.pinv(o); res, fitted = a - h @ a, h @ a
        stat = abs(fit.tvalues[j])
        hits, xi = 0, np.linalg.inv(X.T @ X)
        hh = np.einsum("ij,jk,ik->i", X, xi, X)
        for _ in range(N_PERM):
            yy = fitted + rng.permutation(res)
            bb = np.linalg.lstsq(X, yy, rcond=None)[0]; ee = yy - X @ bb
            se3 = np.sqrt((xi @ (X.T * (ee / (1 - hh)) ** 2) @ X @ xi)[j, j])
            hits += abs(bb[j] / se3) >= stat - 1e-12
        out.append((name, fit.params[j], *fit.conf_int()[j], (hits + 1) / (N_PERM + 1)))
    w = pd.DataFrame(out, columns=["term", "log_payment", "low", "high", "p_permutation"])
    w.round(4).to_csv(ART / "russia_bonus_who_pays.csv", index=False)
    print(w.round(3).to_string())


if __name__ == "__main__":
    main()
