"""Drafting step 16: do higher payments go with more men signing? Contracts by region, read off published charts. Design fixed in conflict-zdj.5.30.

Kluge's two charts give recruits a day for unlabelled dots placed by population; chart_populations.csv says which region each population belongs to.
He divides regional spending by the payment in force, so a wrong or late payment pushes the slope down: part D measures how far.
"""
from __future__ import annotations

import importlib
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from PIL import Image
from scipy import ndimage
from scipy.optimize import minimize
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
step13 = importlib.import_module("13_bonus_tests")
RAW, OUT, ART, N_PERM = step13.RAW, step13.OUT, step13.ART, step13.N_PERM
PERIOD = {"2023 to mid-2024": ("2023-01", "2024-06"), "late 2024": ("2024-10", "2024-12"), "March 2025": ("2025-03", "2025-03")}
NAMES = {"Ямало-Ненецкий АО": "Ямало-Ненецкий автономный округ", "Чувашия": "Чувашская Республика", "Чечня": "Чеченская Республика", "Удмуртия": "Удмуртская Республика"}


def vector_dots() -> np.ndarray:
    """The 37 markers of Figure 7, from the vector drawing: population in millions, recruits a day."""
    svg = subprocess.run(["pdftocairo", "-svg", "-f", "10", "-l", "10", RAW / "russia_signings" / "kluge.pdf", "-"], capture_output=True, check=True, text=True).stdout
    dots = []
    for p in re.findall(r"<path([^>]*?)/>", svg):
        if 'fill="rgb(53.334045%' in p:
            n = np.array(re.findall(r"-?\d+\.?\d*", re.search(r' d="([^"]+)"', p)[1]), float).reshape(-1, 2)
            dots.append((n.min(0) + n.max(0)) / 2)
    d = np.array(dots)  # the axes: 0 to 10 million between x = 95.885 and 504.14, 0 to 80 recruits between y = 414.86 and 155.17
    return np.column_stack([(d[:, 0] - 95.885) / 40.8255, (414.86 - d[:, 1]) / 3.24618])


def image_dots() -> np.ndarray:
    """The 36 markers of the March chart; touching markers are split by fitting discs of the marker's size."""
    a = np.asarray(Image.open(RAW / "russia_signings" / "kluge.jpeg").convert("RGB")).astype(int)
    lab, _ = ndimage.label(np.abs(a - [91, 155, 213]).sum(2) < 60)
    rng, dots = np.random.default_rng(2026), []
    for i, box in enumerate(ndimage.find_objects(lab), 1):
        blob = lab[box] == i
        size, (yy, xx) = blob.sum(), np.mgrid[box]
        if size < 300:  # the dotted trend line
            continue
        if size < 560:
            dots.append((np.median(xx[blob]), np.median(yy[blob])))
            continue
        k = 3 if size > 1200 else 2
        inside = np.column_stack([xx[blob], yy[blob]]).astype(float)

        def miss(p):
            gap = np.min([np.hypot(xx - p[2 * j], yy - p[2 * j + 1]) for j in range(k)], axis=0)
            return np.abs(np.clip(13.2 - gap, 0, 1) - blob).sum()
        best = min((minimize(miss, inside[rng.choice(len(inside), k)].ravel(), method="Nelder-Mead", options={"maxiter": 600}) for _ in range(200)), key=lambda f: f.fun)
        dots += [tuple(best.x[2 * j:2 * j + 2]) for j in range(k)]
    d = np.array(dots)  # gridlines every half million from x = 113.5, every ten recruits from y = 1200
    return np.column_stack([(d[:, 0] - 113.5) / 413.7, (1200 - d[:, 1]) / 17.105])


def assign(dots: np.ndarray, pop: pd.Series, wide: float) -> pd.Series:
    gap = np.abs(dots[:, 0][:, None] - pop.to_numpy()[None])
    at = gap.argmin(0)
    if len(set(at)) < len(at) or (gap.min(0) > .004 + wide * pop.to_numpy()).any():
        raise SystemExit(f"dots and populations do not pair off: {pop[gap.min(0) > .004 + wide * pop.to_numpy()].to_dict()}")
    return pd.Series(dots[at, 1], pop.index)


def build(r: pd.DataFrame) -> pd.DataFrame:
    m = pd.read_csv(RAW / "handcoded_signings" / "chart_populations.csv").set_index("code")
    q4 = assign(vector_dots(), m.population_q4, 0)
    march = assign(image_dots(), m.population_march.dropna().drop("MOS"), .003)
    march["MOS"] = 49.0  # stated in the post, outside the chart
    i = pd.read_csv(RAW / "russia_signings" / "istories.csv")
    full = {**{v: k for k, v in r.mortality_name.items()}, **{v: k for k, v in r.mediazona_name.items()}}
    i["code"] = [full.get(n) or full.get(f"Республика {n}") or full.get(NAMES.get(n)) for n in i.region]
    lost = i[i.code.isna() & ~i.region.str.endswith("*")].region.tolist()
    if lost:
        raise SystemExit(f"regions without a code: {lost}")
    i = i.dropna(subset=["code"]).set_index("code")
    return pd.DataFrame({"2023 to mid-2024": i.contract / 547, "late 2024": q4, "March 2025": march, "mobilised_2022": i.mobilised}).reindex(r.index)


def perm_fit(y, x, g, t, rng):
    """Log signings on log payment with region and period constants; errors by region; whole payment histories move between regions seen in the same periods."""
    D = pd.DataFrame({"y": y, "x": x, "g": g, "t": t})
    Z = pd.concat([pd.get_dummies(D.g), pd.get_dummies(D.t, drop_first=True)], axis=1).to_numpy(float)
    Mz = np.eye(len(D)) - Z @ np.linalg.pinv(Z)
    yt, xt = Mz @ D.y, Mz @ D.x
    b = (xt @ yt) / (xt @ xt)
    e = yt - b * xt
    s = pd.Series(xt * e).groupby(D.g.to_numpy()).sum()
    se = np.sqrt((s**2).sum() * len(s) / (len(s) - 1)) / (xt @ xt)
    wide = D.pivot(index="g", columns="t", values="x")
    kind = wide.notna().astype(int).astype(str).agg("".join, axis=1)
    hits = 0
    for _ in range(N_PERM):
        w = wide.copy()
        for _, rows in kind.groupby(kind):
            w.loc[rows.index] = wide.loc[rng.permutation(rows.index)].to_numpy()
        z = Mz @ w.to_numpy()[w.index.get_indexer(D.g), w.columns.get_indexer(D.t)]
        hits += abs((z @ yt) / (z @ z)) >= abs(b) - 1e-12
    return b, se, (hits + 1) / (N_PERM + 1), len(s)


def main() -> None:
    r, pay, _, deaths = step13.load()
    s = build(r)
    s.round(3).to_csv(OUT / "russia_signings.csv")
    print(s.notna().sum().to_dict())
    paid = pd.DataFrame({k: pay[pd.period_range(a, b, freq="M")].mean(axis=1) for k, (a, b) in PERIOD.items()})
    rate = np.log(s[list(PERIOD)].div(r.men, axis=0))
    rng = np.random.default_rng(2026)

    rows = []
    vol, mob = deaths["volunteers"], deaths["mobilised and prisoners"]
    later = pd.DataFrame({k: vol[pd.period_range(pd.Period(a) + 2, pd.Period(b) + 7, freq="M")].sum(axis=1) for k, (a, b) in PERIOD.items()}).div(r.men, axis=0)
    for k in PERIOD:
        ok = rate[k].notna() & (later[k] > 0)
        rho, p = spearmanr(rate[k][ok], later[k][ok])
        rows.append((f"signings and later deaths of volunteers, {k}", ok.sum(), rho, p))
    for a, b in (("2023 to mid-2024", "late 2024"), ("late 2024", "March 2025")):
        ok = rate[[a, b]].notna().all(axis=1) & (later[[a, b]] > 0).all(axis=1)
        rho, p = spearmanr((rate[b] - rate[a])[ok], np.log(later[b] / later[a])[ok])
        rows.append((f"change in signings and change in deaths, {a} to {b}", ok.sum(), rho, p))
    for a, b in (("2023 to mid-2024", "late 2024"), ("late 2024", "March 2025")):
        ok = rate[[a, b]].notna().all(axis=1)
        rho, p = spearmanr(rate[a][ok], rate[b][ok])
        rows.append((f"the two sources against each other, {a} and {b}", ok.sum(), rho, p))
    v = pd.DataFrame(rows, columns=["check", "regions", "spearman", "p"]).round(4)
    v.to_csv(ART / "russia_signings_check.csv", index=False)
    print(v.to_string(index=False))

    rows = []
    for k in PERIOD:
        d = pd.DataFrame({"y": rate[k], "pay": paid[k], "income": np.log(r.income), "poor": r.poor / 10}).dropna()
        for name, cols in (("alone", ["pay"]), ("with income and poverty", ["pay", "income", "poor"])):
            f = sm.OLS(d.y, sm.add_constant(d[cols])).fit(cov_type="HC3")
            rows.append((f"A level, {k}, {name}", len(d), f.params["pay"], f.bse["pay"], f.pvalues["pay"], np.nan))
    long = pd.concat([pd.DataFrame({"y": rate[k], "x": paid[k], "t": k}) for k in PERIOD]).dropna().rename_axis("g").reset_index()
    for name, keep in (("B MAIN: within region, all three periods", list(PERIOD)), ("B within region, 2023 to mid-2024 and late 2024", list(PERIOD)[:2]), ("B within region, late 2024 and March 2025", list(PERIOD)[1:])):
        d = long[long.t.isin(keep)]
        d = d[d.groupby("g").t.transform("size") > 1]
        b, se, p, n = perm_fit(d.y.to_numpy(), d.x.to_numpy(), d.g.to_numpy(), d.t.to_numpy(), rng)
        rows.append((name, n, b, se, np.nan, p))
    t = pd.DataFrame(rows, columns=["test", "regions", "elasticity", "se", "p_hc3", "p_permutation"])
    t["low"], t["high"] = t.elasticity - 1.96 * t.se, t.elasticity + 1.96 * t.se
    t.round(4).to_csv(ART / "russia_signings_tests.csv", index=False)
    print(t.round(3).to_string(index=False))

    rows = []
    for k in PERIOD:
        x = pd.read_csv(OUT / "russia_bonus_months.csv").query("month >= @PERIOD[@k][0] and month <= @PERIOD[@k][1]")
        ok = s[k].notna()
        f = sm.OLS(np.log(s[k][ok]), sm.add_constant(np.log(r.men[ok]))).fit(cov_type="HC3")
        rows.append((k, ok.sum(), f.params["men"], f.bse["men"], f.rsquared, rate[k][ok].std(), paid[k][ok].std(), np.exp(rate[k][ok].quantile(.75) - rate[k][ok].quantile(.25)), np.exp(paid[k][ok].quantile(.75) - paid[k][ok].quantile(.25)), np.log(x.groupby("code").regional_rubles.mean().reindex(s.index)[ok].clip(lower=1e4)).std()))
    q = pd.DataFrame(rows, columns=["period", "regions", "slope_on_men", "se", "r2", "sd_log_rate", "sd_log_payment", "rate_quartile_ratio", "payment_quartile_ratio", "sd_log_regional_payment"]).round(3)
    q.to_csv(ART / "russia_signings_quota.csv", index=False)
    print(q.to_string(index=False))

    # D: spending divided by a phased-in payment, when the true effect is known. Late 2024 against March 2025; payments reach the budget one or two months after signing
    reg = pd.read_csv(OUT / "russia_bonus_months.csv").pivot(index="code", columns="month", values="regional_rubles")
    reg.columns = pd.PeriodIndex(reg.columns, freq="M")
    codes = s.index[s["late 2024"].notna() & s["March 2025"].notna()]
    reg, full = reg.loc[codes], np.exp(pay.loc[codes])
    rows = []
    for true in (0, .3, .6):
        for lag in (0, 1, 2):
            def seen(months):
                return np.log(pd.concat([(full[m - lag]**true * reg[m - lag]) / reg[[m, m - 1, m - 2]].mean(axis=1) for m in months], axis=1).mean(axis=1))
            dy = seen([pd.Period("2025-03")]) - seen(list(pd.period_range("2024-10", "2024-12", freq="M")))
            dx = paid.loc[codes, "March 2025"] - paid.loc[codes, "late 2024"]
            rows.append((true, lag, np.polyfit(dx, dy, 1)[0]))
    e = pd.DataFrame(rows, columns=["true_elasticity", "months_to_pay", "estimated"]).round(3)
    e.to_csv(ART / "russia_signings_method.csv", index=False)
    print(e.to_string(index=False))


if __name__ == "__main__":
    main()
