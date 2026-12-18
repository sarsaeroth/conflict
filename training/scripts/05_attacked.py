"""Training step 05: does US training rise after a US rival uses force against a state? (design in conflict-zdj.9.16)

Events come from the Correlates of War dispute participants file: a state on the opposite side of a dispute in which a rival of the United States used force.
Outcomes: officers in the IMET programme 1970-2009 (Savage and Caverley's file) and all trainees 1999-2017 (Joyce, McLauchlin and Seymour's).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
REPO, ART = ROOT.parent, ROOT / "artifacts"
N_PERM = 10_000
# Hand list: states the United States treated as adversaries, with the years. (first, last) inclusive.
RIVALS = {365: [(1946, 1991), (2000, 2100)], 710: [(1949, 1971), (1989, 2100)], 731: [(1948, 2100)], 40: [(1960, 2100)], 630: [(1979, 2100)],
          645: [(1990, 2003)], 620: [(1973, 2003)], 816: [(1975, 1994)], 652: [(1946, 2100)]}
US_WARS = {645: 2002, 700: 2002}  # Iraq and Afghanistan from 2002: training there is part of a US war


def rival(ccode: int, year: int) -> bool:
    return any(a <= year <= b for a, b in RIVALS.get(int(ccode), []))


def events() -> pd.DataFrame:
    """One row per target, year and kind of attacker (rival or other): a state on the other side used force."""
    m = pd.read_csv(REPO / "cyber/data/raw/mid/MIDB 5.0.csv")
    m = m[m.styear >= 1960]
    v = pd.read_csv(REPO / "trade/data/raw/unga_voting/IdealpointestimatesFP_2026FP.csv", usecols=["ccode", "year", "IdealPointFP"])
    us = v[v.ccode.eq(2)].set_index("year").IdealPointFP
    v["far"] = (v.IdealPointFP - v.year.map(us)).abs()
    v["far"] = v.far > v.year.map(v[v.ccode.ne(2)].groupby("year").far.median())
    far = v.set_index(["ccode", "year"]).far.to_dict()
    with_us = set(m[m.ccode.eq(2)].dispnum)
    rows = []
    for disp, g in m.groupby("dispnum"):
        for a in g[g.hostlev >= 4].itertuples():
            for t in g[g.sidea != a.sidea].itertuples():
                rows.append((int(t.ccode), int(t.styear), "rival" if rival(a.ccode, a.styear) else "other", int(a.ccode), int(disp), disp in with_us, far.get((a.ccode, a.styear)),
                             bool(max(a.fatality, t.fatality) >= 1 or max(a.hostlev, t.hostlev) == 5)))
    e = pd.DataFrame(rows, columns=["ccode", "year", "attacker", "by", "dispnum", "us_in_dispute", "attacker_far_from_us", "deadly"])
    return e.drop_duplicates()


def panels() -> dict[str, pd.DataFrame]:
    codes = __import__("02_panel").codes()
    g = pyreadr.read_r(str(REPO / "trade/data/raw/cepii_gravity/unpacked/Gravity_V202211.rds"))[None]
    exists = set(map(tuple, g[g.country_exists_o.eq(1)][["iso3_o", "year"]].drop_duplicates().to_numpy()))
    s = pd.read_csv(ROOT / "data/raw/imet_1970_2009/imet.csv", usecols=["ccode", "year", "numberstudents"], low_memory=False)
    s["iso3"] = s.ccode.map(codes)
    s = s[[(i, y) in exists for i, y in zip(s.iso3, s.year)]]
    s["y"] = np.log1p(s.numberstudents)
    t = pd.read_stata(ROOT / "data/raw/train_the_world/traintheworld.tab")
    t = t[t.year.between(1999, 2017) & t.NATOAndOthers.eq(0) & t.regforce.eq(1)].dropna(subset=["log_trainees"])
    t = t.assign(ccode=t.ccode.astype(int), year=t.year.astype(int), y=t.log_trainees)
    out = {}
    for name, d in (("IMET officers, 1970-2009", s), ("all trainees, 1999-2017", t)):
        d = d[[not rival(c, y) and not (c in US_WARS and y >= US_WARS[c]) for c, y in zip(d.ccode, d.year)]]
        out[name] = d[["ccode", "year", "y"]].reset_index(drop=True)
    return out


def windows(d: pd.DataFrame, e: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    for kind in ("rival", "other"):
        hit = set(map(tuple, e[e.attacker.eq(kind)][["ccode", "year"]].to_numpy()))
        d[f"after_{kind}"] = [float(any((c, y - k) in hit for k in (1, 2, 3))) for c, y in zip(d.ccode, d.year)]
        d[f"before_{kind}"] = [float(any((c, y + k) in hit for k in (1, 2, 3))) for c, y in zip(d.ccode, d.year)]
    return d


def fit(d: pd.DataFrame, leads: bool = False):
    f = "y ~ after_rival + after_other + C(ccode) + C(year)" + (" + before_rival + before_other" if leads else "")
    return smf.ols(f, d).fit(cov_type="cluster", cov_kwds={"groups": d.ccode.to_numpy()})


def shuffled(d: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Coefficients on after_rival and after_other, and their difference, when whole event histories are handed to other countries."""
    dummies = np.column_stack([pd.get_dummies(d.ccode).to_numpy(float), pd.get_dummies(d.year).to_numpy(float)[:, 1:]])
    q, _ = np.linalg.qr(dummies)
    y = d.y.to_numpy() - q @ (q.T @ d.y.to_numpy())
    countries = np.array(sorted(d.ccode.unique()))
    years = np.arange(d.year.min(), d.year.max() + 1)
    hist = {k: d.pivot(index="ccode", columns="year", values=k).reindex(index=countries, columns=years).fillna(0).to_numpy() for k in ("after_rival", "after_other")}
    row, col = np.searchsorted(countries, d.ccode.to_numpy()), d.year.to_numpy() - years[0]
    out = np.empty((N_PERM, 3))
    for j in range(N_PERM):
        p = rng.permutation(len(countries))
        x = np.column_stack([hist["after_rival"][p][row, col], hist["after_other"][p][row, col]])
        x = x - q @ (q.T @ x)
        b = np.linalg.lstsq(x, y, rcond=None)[0]
        out[j] = b[0], b[1], b[0] - b[1]
    return out


def main() -> None:
    e = events()
    rng = np.random.default_rng(2026)
    rows, checks, counts = [], [], []
    for name, d0 in panels().items():
        d = windows(d0, e)
        m = fit(d)
        null = shuffled(d, rng)
        seen = np.array([m.params["after_rival"], m.params["after_other"], m.params["after_rival"] - m.params["after_other"]])
        p_shuffle = (1 + (np.abs(null) >= np.abs(seen)).sum(0)) / (N_PERM + 1)
        diff = m.t_test("after_rival - after_other = 0")
        for i, (label, se, p) in enumerate((("after a rival's use of force", m.bse["after_rival"], m.pvalues["after_rival"]), ("after another state's use of force", m.bse["after_other"], m.pvalues["after_other"]),
                                            ("difference, rival minus other", float(diff.sd[0][0]), float(diff.pvalue)))):
            rows.append((name, label, seen[i], float(np.exp(seen[i])), se, p, p_shuffle[i], int(m.nobs), d.ccode.nunique()))
        lead = fit(d, leads=True)
        for k in ("before_rival", "before_other"):
            checks.append((name, "three years before a rival's use of force (check)" if k == "before_rival" else "three years before another state's use of force (check)", lead.params[k], lead.bse[k], lead.pvalues[k], np.nan))
        counts.append((name, int(d.after_rival.sum()), d[d.after_rival.eq(1)].ccode.nunique(), int(d.after_other.sum()), d[d.after_other.eq(1)].ccode.nunique()))
        variants = {"without Ukraine and Georgia": (d0[~d0.ccode.isin([369, 372])], e), "disputes the US joined left out": (d0, e[~e.us_in_dispute]),
                    "attacker by UN votes: far from the US, not the hand list": (d0, e.dropna(subset=["attacker_far_from_us"]).assign(attacker=lambda x: np.where(x.attacker_far_from_us, "rival", "other")))}
        # Added after the results: most recorded uses of force are small (seizures, shots across a border), so the same test on disputes with deaths or war
        variants["only disputes with deaths or war (added after the results)"] = (d0, e[e.deadly])
        if name.startswith("IMET"):
            nato_and_others = pd.read_stata(ROOT / "data/raw/train_the_world/traintheworld.tab").query("NATOAndOthers == 1").ccode.astype(int).unique()
            variants["without NATO members, Japan, Australia, New Zealand"] = (d0[~d0.ccode.isin(nato_and_others)], e)
            variants["1970-1989 only"], variants["1990-2009 only"] = (d0[d0.year < 1990], e), (d0[d0.year >= 1990], e)
        for label, (dd, ee) in variants.items():
            v = fit(windows(dd, ee))
            checks.append((name, label, v.params["after_rival"], v.bse["after_rival"], v.pvalues["after_rival"], int(windows(dd, ee).query("after_rival == 1").ccode.nunique())))
        loo = [fit(d[d.ccode.ne(c)]).params["after_rival"] for c in d[d.after_rival.eq(1)].ccode.unique()]
        checks.append((name, f"leaving out each attacked country in turn: lowest and highest ({len(loo)} countries)", min(loo), np.nan, np.nan, np.nan))
        checks.append((name, "", max(loo), np.nan, np.nan, np.nan))
    t = pd.DataFrame(rows, columns=["outcome", "window", "b", "ratio", "se", "p_cluster", "p_shuffle", "country_years", "countries"])
    head = t[(t.window.eq("after a rival's use of force")) | (t.outcome.str.startswith("IMET") & t.window.str.startswith("difference"))].index
    t.loc[head, "p_holm"] = multipletests(t.loc[head, "p_shuffle"], method="holm")[1]
    t.round(4).to_csv(ART / "attacked_tests.csv", index=False)
    c = pd.DataFrame(checks, columns=["outcome", "check", "b", "se", "p_cluster", "countries_hit"])
    c.round(4).to_csv(ART / "attacked_checks.csv", index=False)
    n = pd.DataFrame(counts, columns=["outcome", "country_years_after_rival", "countries_after_rival", "country_years_after_other", "countries_after_other"])
    n.to_csv(ART / "attacked_counts.csv", index=False)
    pd.set_option("display.width", 250)
    for x in (n, t, c):
        print(x.round(3).to_string(index=False), "\n")


if __name__ == "__main__":
    main()
