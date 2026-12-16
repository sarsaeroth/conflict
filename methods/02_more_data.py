"""Follow-ups to cyber step 22 and sabotage step 17, added after those results were seen (beads conflict-ezz.7). Run after both.

1. The same trial with the covariates repeated 1, 10 and 50 times: is the failure only a matter of sample size, or of the clustered errors?
2. Sabotage estimates leaving out one state at a time.
3. Script 20's Internet-access models with a linear year term. Writes artifacts/more_data.csv, leave_one_out.csv and internet_with_year.csv.
"""
from __future__ import annotations

import importlib
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "cyber" / "scripts")]
import partial
cyber = importlib.import_module("22_partial_observability")
sys.path.insert(0, str(HERE.parent / "sabotage" / "scripts"))
sabotage = importlib.import_module("17_partial_observability")
warnings.filterwarnings("ignore")
ART, DRAWS = HERE / "artifacts", 100
SAB = [["size", "border", "aid", "const"], ["const"], [], ["size", "democracy", "const"]]


def one(job):
    model, X, g, truth, prior, seed = job
    y = (np.random.default_rng(seed).random(len(X[0])) < partial.parts(model, "logit", X, truth)[0]).astype(int)
    f = partial.fit(model, X, y, g, prior=prior, starts=2, seed=seed, first=truth)
    return f["b"], f["se"], f["se_plain"]


def more(name, model, d, cols, cases, at, y, group, pool) -> list:
    rows, small = [], [d[e].to_numpy(float) for e in cols]
    for times in (1, 10, 50):
        D = pd.concat([d.assign(g=d[group].astype(str) + f"_{i}") for i in range(times)], ignore_index=True)
        X = [D[e].to_numpy(float) for e in cols]
        for label, b, right, wrong in cases:
            b = partial.calibrate(model, small, np.asarray(b, float), at, d[y].mean())
            o = pool.map(one, [(model, X, D["g"].to_numpy(), b, partial.prior_for(cols, True), 9000 + i) for i in range(DRAWS)])
            B = np.array([z[0] for z in o])
            for k, errors in ((1, "clustered"), (2, "plain")):
                S = np.array([z[k] for z in o])
                ok, sig = np.abs(B - b) <= 1.96 * S, np.abs(B / S) > 1.96
                rows.append((name, label, times, len(D), errors, ok[:, right].mean(), ok[:, wrong].mean(), sig[:, right].mean(), sig[:, wrong].mean()))
    return rows


def main() -> None:
    d, i, s = cyber.dyad_years(), cyber.incidents(), sabotage.panel()
    with Pool() as pool:
        rows = more("espionage", "strategic", d, [["actor_internet", "target_internet", "mil_lag", "esp_lag", "const"], ["const"], [], ["target_internet", "year", "const"]],
                    [("more attacks", [0, -.7, -.5, -1.5, 0, -1, 0, 0, 0], 1, 6), ("better detection", [0, 0, -.5, -1.5, 0, -1, .7, 0, 0], 6, 1)], 4, "esp", "dyad", pool)
        rows += more("political response", "split", i, [["coercive", "quick", "const"], ["coercive", "victim", "const"]],
                     [("awareness", [.9, .6, 0, 0, 1.7, -.5], 0, 3), ("willingness to answer", [0, .6, 0, .9, 1.7, -.5], 3, 0)], 2, "responded", "dyad", pool)
        rows += more("sabotage", "strategic", s, SAB, [("more attacks", [-.7, -1, 0, 0, -1, 0, .3, 0], 0, 5), ("better detection", [0, -1, 0, 0, -1, .7, .3, 0], 5, 0)], 3, "hit", "country", pool)
    t = pd.DataFrame(rows, columns=["application", "works_through", "times_our_data", "rows", "errors", "covers_right", "covers_wrong", "right_side_found", "wrong_side_blamed"])
    t.to_csv(ART / "more_data.csv", index=False)
    print(t.to_string(index=False))

    out, p = [], lambda f, j: 2 * stats.norm.sf(abs(f["b"][j] / f["se"][j]))
    for k in ["none", *sorted(s["country"].unique())]:
        q = s[s["country"] != k]
        y, g = q["hit"].to_numpy(), q["country"].to_numpy()
        f = partial.fit("strategic", [q[e].to_numpy(float) for e in SAB], y, g, prior=partial.prior_for(SAB, True), starts=30)
        l = partial.fit("logit", [q[["size", "border", "aid", "democracy", "const"]].to_numpy(float)], y, g, starts=1)
        out.append((k, -f["b"][2], p(f, 2), f["b"][6], p(f, 6), p(l, 0), p(l, 1), p(l, 2)))
    o = pd.DataFrame(out, columns=["left_out", "strategic_aid", "strategic_aid_p", "strategic_democracy", "strategic_democracy_p", "logit_size_p", "logit_border_p", "logit_aid_p"])
    o.round(4).to_csv(ART / "leave_one_out.csv", index=False)
    print(o.round(3).to_string(index=False))

    out = []
    for last in (2010, 2014):
        q = d[d["year"].rank(method="dense") <= last - 2000]
        for y, name in (("mil", "military action"), ("coer", "coercive cyber"), ("esp", "espionage")):
            for extra in ([], ["year"]):
                m = sm.GLM(q[y], q[[f"{y}_lag", "actor_internet", "target_internet", *extra, "const"]], family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(q["dyad"])[0]})
                out += [(f"2001-{last}", name, bool(extra), v, np.exp(m.params[v]), m.pvalues[v]) for v in ("actor_internet", "target_internet")]
    o = pd.DataFrame(out, columns=["years", "outcome", "year_term", "term", "odds_ratio", "p"])
    o.round(4).to_csv(ART / "internet_with_year.csv", index=False)
    print(o.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
