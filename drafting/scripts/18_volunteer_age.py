"""Drafting step 18: did Russian volunteers get older, and faster than mobilised men, who had no new intake?

Design fixed in conflict-zdj.5.33 before the ages were opened. Age at death, whole country: no source gives it by region.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, ART = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "artifacts"
MAIN, SHORT = ("2023Q1", "2026Q2"), ("2023Q3", "2025Q4")
GROUPS = ["volunteers", "mobilised", "officers", "prisoners"]
N_PERM = 10_000


def newey_west(y: np.ndarray, lags: int = 3) -> float:
    n = len(y)
    x = np.c_[np.ones(n), np.arange(n) - (n - 1) / 2]
    b = np.linalg.pinv(x) @ y
    z = x * (y - x @ b)[:, None]
    m = z.T @ z
    for k in range(1, lags + 1):
        g = z[k:].T @ z[:-k]
        m += (1 - k / (lags + 1)) * (g + g.T)
    a = np.linalg.inv(x.T @ x)
    return 2 * stats.t.sf(abs(b[1]) / np.sqrt((a @ m @ a)[1, 1] * n / (n - 2)), n - 2)


def bootstrap(y: np.ndarray, rng: np.random.Generator, draws: int = N_PERM) -> float:
    """Trend against noise that carries over from quarter to quarter, with the carry-over corrected for a short series."""
    n = len(y)
    x = np.c_[np.ones(n), np.arange(n) - (n - 1) / 2]
    p = np.linalg.pinv(x)
    b = p @ y
    e = y - x @ b
    r = (e[1:] @ e[:-1]) / (e[:-1] @ e[:-1])
    r = min(max(r + (2 + 4 * r) / n, 0), .95)
    a = rng.normal(size=(draws, n)) * (e[1:] - r * e[:-1]).std(ddof=2)
    a[:, 0] /= np.sqrt(1 - r * r)
    for t in range(1, n):
        a[:, t] += r * a[:, t - 1]
    return (1 + (abs(a @ p[1]) >= abs(b[1])).sum()) / (draws + 1)


def changes(y: np.ndarray) -> float:
    return stats.ttest_1samp(np.diff(y), 0).pvalue


def interval(y: np.ndarray) -> tuple[float, float]:
    """95% interval for the change per year, from the quarter-to-quarter changes."""
    d = np.diff(y)
    half = stats.t.ppf(.975, len(d) - 1) * stats.sem(d)
    return 4 * (d.mean() - half), 4 * (d.mean() + half)


def trial() -> pd.DataFrame:
    """How often each test reports a trend in 14 quarters of made-up data."""
    rng, rows = np.random.default_rng(2026), []
    for slope in (0, .125, .25, .5):
        for rho in (0, .4, .7, .9):
            hits = np.zeros(3)
            for _ in range(1_000):
                z = rng.normal(size=14) * .4 * np.sqrt(1 - rho**2)
                z[0] /= np.sqrt(1 - rho**2)
                for t in range(1, 14):
                    z[t] += rho * z[t - 1]
                y = z + slope * np.arange(14)
                hits += [newey_west(y) < .05, bootstrap(y, rng, 199) < .05, changes(y) < .05]
            rows.append((slope * 4, rho, *(hits / 1_000)))
    return pd.DataFrame(rows, columns=["years_of_age_per_year", "carry_over", "newey_west", "bootstrap", "changes"])


def summary(file: str) -> pd.DataFrame:
    d = pd.read_csv(RAW / "russia_losses" / file)
    rows = []
    for (g, q), x in d.groupby(["group", "quarter"], sort=True):
        a = np.repeat(x.age.to_numpy(), x.deaths.to_numpy())
        rows.append((g, q, len(a), a.mean(), np.median(a), (a >= 45).mean(), (a < 25).mean(), ((a >= 25) & (a < 50)).mean(), (a >= 50).mean(), a.std()))
    return pd.DataFrame(rows, columns=["group", "quarter", "deaths", "mean_age", "median_age", "share_45_up", "share_under_25", "share_25_49", "share_50_up", "spread"])


def main() -> None:
    t = trial()
    t.round(3).to_csv(ART / "russia_age_trial.csv", index=False)
    print(t.round(3).to_string(index=False))

    s = summary("age_group_quarter.csv")
    s[s.group.isin(GROUPS)].round(3).to_csv(ART / "russia_age_by_quarter.csv", index=False)
    print(s[s.group.isin(GROUPS)].pivot(index="quarter", columns="group", values="mean_age").round(1).to_string())

    rng, rows = np.random.default_rng(2026), []
    for name, a, b, measure, window in (
            ("A1 volunteers", "volunteers", None, "mean_age", MAIN), ("A2 volunteers minus mobilised", "volunteers", "mobilised", "mean_age", MAIN),
            ("A1 shorter window", "volunteers", None, "mean_age", SHORT), ("A2 shorter window", "volunteers", "mobilised", "mean_age", SHORT),
            ("A2 median", "volunteers", "mobilised", "median_age", MAIN), ("A2 share 45 or over", "volunteers", "mobilised", "share_45_up", MAIN),
            ("volunteers minus officers", "volunteers", "officers", "mean_age", MAIN), ("volunteers minus officers, shorter window", "volunteers", "officers", "mean_age", SHORT),
            ("mobilised alone", "mobilised", None, "mean_age", MAIN), ("officers alone", "officers", None, "mean_age", MAIN),
            ("prisoners alone (exploratory)", "prisoners", None, "mean_age", MAIN), ("prisoners minus mobilised (exploratory)", "prisoners", "mobilised", "mean_age", MAIN)):
        w = s.pivot(index="quarter", columns="group", values=measure).loc[window[0]:window[1]]
        y = (w[a] - (w[b] if b else 0)).to_numpy()
        rows.append((name, measure, *window, y[0], y[-1], 4 * np.diff(y).mean(), *interval(y), changes(y), bootstrap(y, rng)))
    r = pd.DataFrame(rows, columns=["test", "measure", "first", "last", "at_start", "at_end", "change_per_year", "ci_low", "ci_high", "p", "p_bootstrap_lenient"])
    r.round(4).to_csv(ART / "russia_age_tests.csv", index=False)
    print(r.round(3).to_string(index=False))

    # Added after the results: the average stood still while both ends of the age range grew
    rows = []
    for a, b in (("volunteers", None), ("volunteers", "mobilised"), ("volunteers", "officers")):
        for measure in ("share_under_25", "share_25_49", "share_50_up", "spread"):
            for window in (MAIN, SHORT):
                w = s.pivot(index="quarter", columns="group", values=measure).loc[window[0]:window[1]]
                y = (w[a] - (w[b] if b else 0)).to_numpy()
                rows.append((a + (f" minus {b}" if b else ""), measure, *window, y[0], y[-1], 4 * np.diff(y).mean(), *interval(y), changes(y), bootstrap(y, rng)))
    e = pd.DataFrame(rows, columns=["group", "measure", "first", "last", "at_start", "at_end", "change_per_year", "ci_low", "ci_high", "p", "p_bootstrap_lenient"])
    e.round(4).to_csv(ART / "russia_age_added_checks.csv", index=False)
    print(e.round(3).to_string(index=False))

    # Men whose deaths were confirmed between September and December 2026, against those already listed for the same quarter
    old = summary("age_group_quarter_september.csv")
    m = old.merge(s, on=["group", "quarter"], suffixes=("_september", "_december"))
    m["added"] = m.deaths_december - m.deaths_september
    m["mean_age_added"] = (m.mean_age_december * m.deaths_december - m.mean_age_september * m.deaths_september) / m.added
    m = m[m.group.isin(["volunteers", "mobilised"]) & m.quarter.between(*MAIN)]
    m = m[["group", "quarter", "deaths_september", "added", "mean_age_september", "mean_age_added", "mean_age_december"]]
    m.round(3).to_csv(ART / "russia_age_late_confirmed.csv", index=False)
    print(m.round(2).to_string(index=False))

    pay = pd.read_csv(OUT / "russia_bonus_months.csv")
    pay["quarter"] = pd.PeriodIndex(pay.month, freq="M").asfreq("Q").astype(str)
    level = pay.assign(total=pay.regional_rubles + pay.federal_rubles).groupby("quarter").total.mean()
    age = s[s.group.eq("volunteers")].set_index("quarter").mean_age
    rows = []
    for lag in (1, 2):
        x = np.log(level.where(level > 0)).diff().shift(lag).reindex(age.index).loc[MAIN[0]:MAIN[1]]
        y = age.diff().loc[MAIN[0]:MAIN[1]]
        ok = x.notna() & y.notna() & np.isfinite(x)
        rho, p = stats.spearmanr(x[ok], y[ok])
        rows.append((lag, ok.sum(), rho, p))
    c = pd.DataFrame(rows, columns=["quarters_earlier", "quarters", "rank_correlation", "p"])
    c.round(4).to_csv(ART / "russia_age_payments.csv", index=False)
    print(c.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
