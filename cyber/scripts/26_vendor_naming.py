"""Do security companies name the state less often when the hacking group comes from their own bloc?

Rows are report x group; only groups two or more publishers wrote about. `named` = the report says in its own voice which state or country
the group is from (coded blind to the publisher; see data/raw/handcoded_vendor_reports/CODEBOOK.md). Hypotheses, codes and model were fixed in conflict-1re
before codes and publishers were joined. The main test leaves out non-commercial authors and groups with no known country.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
RAW, ART = ROOT / "data/raw/handcoded_vendor_reports", ROOT / "artifacts"
N_PERM, SD = 10_000, 1.5
WEST = set("US GB CA AU NZ IL FR DE IT ES NL RO SK FI SE CH HU BE PL CZ".split())
CRIMINAL = {"FIN7", "TA505", "Indrik Spider", "Outlaw", "Cobalt"}


def bloc(c):
    return "West" if c in WEST else c


def load():
    d = pd.read_csv(RAW / "codes.csv", keep_default_na=False)
    d = d.join(pd.read_csv(RAW / "publishers.csv", keep_default_na=False).set_index("publisher"), on="publisher")
    assert d.home.notna().all()
    d["year_out"] = pd.to_datetime(d.date, errors="coerce").dt.year
    d["vbloc"], d["gbloc"] = d.home.map(bloc), d.group_country.map(bloc)
    d["friendly"] = ((d.vbloc == d.gbloc) & (d.gbloc != "")).astype(float)
    d["named"] = d.origin.isin(["state", "place"]).astype(float)
    d["state"], d["clue"] = (d.origin == "state").astype(float), (d.origin != "none").astype(float)
    d["age"] = d.year_out - pd.to_numeric(d.year, errors="coerce")
    d["has_ioc"] = (d.indicators >= 5).astype(float)
    return d


def dummies(s):
    return pd.get_dummies(s).to_numpy(float)


def fit(d, y, extra=None):
    """Penalised logit: friendly, year, (extra) with weak priors; group and company effects with sd 1.5. Returns coefficient, SE."""
    f = d.friendly.to_numpy()
    X = [np.ones(len(d)), f, (d.year_out - 2017).fillna(0).to_numpy() / 3]
    if extra is not None:
        X += [extra, f * extra]
    k = len(X)
    X = np.column_stack(X + [dummies(d.group), dummies(d.company)])
    w = np.r_[np.full(k, 1 / 25), np.full(X.shape[1] - k, 1 / SD**2)]
    y = y.to_numpy()

    def goal(b):
        z = X @ b
        return np.logaddexp(0, z).sum() - y @ z + .5 * (w * b) @ b, X.T @ (expit(z) - y) + w * b

    b = minimize(goal, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 3000}).x
    p = expit(X @ b)
    se = np.sqrt(np.diag(np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X + np.diag(w))))
    j = 1 if extra is None else k - 1
    return b[j], se[j]


def within(d, y):
    """Mean within-group difference, friendly minus other companies, weighted by n1*n0/(n1+n0); and the weights' total."""
    g, f, v = d.group.to_numpy(), d.friendly.to_numpy(), y.to_numpy()
    codes_, _ = pd.factorize(g)
    n1, n = np.bincount(codes_, f), np.bincount(codes_)
    s1, s = np.bincount(codes_, f * v), np.bincount(codes_, v)
    n0 = n - n1
    ok = (n1 > 0) & (n0 > 0)
    if not ok.any():
        return np.nan, 0
    w = (n1 * n0 / n)[ok]
    return float((w * (s1[ok] / n1[ok] - (s - s1)[ok] / n0[ok])).sum() / w.sum()), int(n1[ok].sum())


def permute(d, y, rng):
    """Shuffle home blocs across companies, keeping each company's reports together."""
    obs, _ = within(d, y)
    comp = d.drop_duplicates("company")[["company", "vbloc"]]
    idx = d.company.map(dict(zip(comp.company, range(len(comp))))).to_numpy()
    b, g, e = comp.vbloc.to_numpy(), d.gbloc.to_numpy(), d[["group"]].copy()
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        e["friendly"] = (rng.permutation(b)[idx] == g).astype(float)
        null[i] = within(e, y)[0]
    null = null[~np.isnan(null)]
    return (1 + (np.abs(null) >= abs(obs) - 1e-12).sum()) / (1 + len(null))


def main():
    rng = np.random.default_rng(2026)
    d = load()
    a = d[d.origin_second != ""]
    n = lambda s: s.isin(["state", "place"])
    pe = (n(a.origin).mean() * n(a.origin_second).mean()) + ((1 - n(a.origin).mean()) * (1 - n(a.origin_second).mean()))
    po = (n(a.origin) == n(a.origin_second)).mean()
    agree = dict(rows=len(a), same_origin=(a.origin == a.origin_second).mean(), same_named=po, kappa_named=(po - pe) / (1 - pe), same_about=(a.about == a.about_second).mean())
    pd.Series(agree).round(3).to_csv(ART / "vendor_agreement.csv", header=["value"])
    print(pd.Series(agree).round(3).to_string())
    base = d[(d.group_country != "") & (d.about == "main")]
    main_ = base[base.commercial == 1]
    sets = {"main": main_, "all authors": base[base.home != ""], "no criminal groups": main_[~main_.group.isin(CRIMINAL)], "also passing mentions": d[(d.group_country != "") & (d.commercial == 1)],
            "without Kaspersky": main_[main_.company != "Kaspersky"]}
    for b in ("West", "RU", "CN"):  # this bloc's groups only: home companies against the rest
        sets[f"{b} groups"] = main_[main_.gbloc == b]
    out = []
    for name, s in sets.items():
        for y in ("named", "state", "clue") if name == "main" else ("named",):
            diff, n1 = within(s, s[y])
            b, se = fit(s, s[y])
            out.append(dict(sample=name, outcome=y, rows=len(s), groups=s.group.nunique(), companies=s.company.nunique(), friendly_rows=int(s.friendly.sum()), friendly_compared=n1,
                            share_friendly=s[y][s.friendly == 1].mean(), share_other=s[y][s.friendly == 0].mean(), within_group_diff=diff, p_shuffle=permute(s, s[y], rng), logit=b, logit_se=se))
    s = main_
    b, se = fit(s, s.named, extra=(s.year_out >= 2017).astype(float).to_numpy())
    out.append(dict(sample="main: friendly x 2017 on", outcome="named", rows=len(s), logit=b, logit_se=se))
    for y, t in (("age", s[s.age.between(0, 20)]), ("has_ioc", s)):
        diff, n1 = within(t, t[y])
        out.append(dict(sample="main", outcome=y, rows=len(t), friendly_rows=int(t.friendly.sum()), friendly_compared=n1, share_friendly=t[y][t.friendly == 1].mean(), share_other=t[y][t.friendly == 0].mean(),
                        within_group_diff=diff, p_shuffle=permute(t, t[y], rng)))
    out = pd.DataFrame(out).round(4)
    out.to_csv(ART / "vendor_naming.csv", index=False)
    print(out.to_string())
    tab = main_.groupby(["vbloc", "gbloc"]).named.agg(["size", "mean"]).round(2)
    tab.to_csv(ART / "vendor_naming_blocs.csv")
    print(tab.loc[["West", "RU", "CN"]].to_string())


if __name__ == "__main__":
    main()
