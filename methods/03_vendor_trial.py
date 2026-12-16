"""Could reports by several security vendors tell "did not see it" from "saw it and kept quiet"? Simulated data only.

Sizes follow the marginal counts of an open corpus of threat reports (Yuldoshkhujaev et al. 2025, CC BY 4.0).
A report passes three stages: the vendor sees the group (s), publishes (r), and names a country (n). Only r*s and n are
recorded. "Friendly" means the hacking group comes from the vendor's own bloc.

A silence   published ~ friendly, over vendor-group pairs another vendor has reported (after Cook et al. 2017). Pools s and r.
B naming    country named ~ friendly, among published pairs (after Nieman and Ring 2015: two sources on one object).
C staged    Nieman's partial observability with the third stage added: one reluctance coefficient shared by r and n,
            and a separate friendly coefficient in s.
Vendor and group effects carry a normal prior (sd 1.5), which is a random-effects model fitted at its mode.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit

ART = Path(__file__).resolve().parent / "artifacts"
N_SIM, EFFECT, SD = 200, -1.5, 1.5
# (friendly on seen, on published, on named)
WORLDS = {"none": (0, 0, 0), "reluctant": (0, 1, 1), "blind": (1, 0, 0), "hush": (0, 1, 0), "unnamed": (0, 0, 1)}
GROUPS = {"China": 34, "Russia": 13, "Iran": 12, "West": 8, "Other": 18}
SIZES = {"real": (1, {"West": 28, "Russia": 2, "China": 2}), "5x groups": (5, {"West": 28, "Russia": 2, "China": 2}),
         "more non-Western vendors": (1, {"West": 28, "Russia": 8, "China": 8})}


def simulate(rng, size, world, special):
    times, homes = SIZES[size]
    g = np.repeat(list(GROUPS), [k * times for k in GROUPS.values()])
    h = np.repeat(list(homes), list(homes.values()))
    G, V = len(g), len(h)
    a, v = [x.ravel() for x in np.meshgrid(np.arange(G), np.arange(V), indexing="ij")]
    friendly = (g[a] == h[v]).astype(float)
    ds, dr, dn = [EFFECT * k for k in WORLDS[world]]
    country = {c: i for i, c in enumerate(GROUPS)}
    bent = special * rng.normal(size=(V, len(GROUPS)))[v, [country[c] for c in g[a]]]
    vend, vname, clear = rng.normal(0, .8, V), rng.normal(0, .8, V), rng.normal(0, 1, G)
    pub, todo = np.zeros(len(a), bool), np.ones(G, bool)
    while todo.any():  # groups fewer than two vendors reported never enter the corpus: redraw them
        act = rng.normal(0, 1.2, G)
        s = expit(-1.9 + act[a] + vend[v] + bent + ds * friendly)
        pub = np.where(todo[a], rng.random(len(a)) < s * expit(1 + dr * friendly), pub)
        todo = np.bincount(a, pub, minlength=G) < 2
    named = rng.random(len(a)) < expit(.8 + clear[a] + vname[v] + dn * friendly)
    return a, v, friendly, pub.astype(float), named.astype(float), G, V


def solve(goal, k, w):
    """Mode of the penalised likelihood and standard errors from its curvature."""
    res = minimize(goal, np.zeros(k), jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    b, e = res.x, 1e-4
    H = np.array([(goal(b + e * i)[1] - goal(b - e * i)[1]) / (2 * e) for i in np.eye(k)])
    return b, np.sqrt(np.clip(np.diag(np.linalg.pinv((H + H.T) / 2)), 1e-12, None))


def design(a, v, f, G, V):
    """Intercept, friendly, group effects, vendor effects."""
    i = np.arange(len(a))
    cells = (np.r_[np.ones(len(a)), f, np.ones(2 * len(a))], (np.tile(i, 4), np.r_[0 * i, 0 * i + 1, 2 + a, 2 + G + v]))
    return csr_matrix(cells, shape=(len(a), 2 + G + V))


def logit(X, y):
    w = np.full(X.shape[1], 1 / SD**2)
    w[:2] = 1 / 25

    def goal(b):
        z = X @ b
        return np.logaddexp(0, z).sum() - y @ z + .5 * (w * b) @ b, X.T @ (expit(z) - y) + w * b

    b, se = solve(goal, X.shape[1], w)
    return b[1] / se[1]


def staged(X, f, pub, named):
    """Parameters: seen (X, its friendly coefficient is visibility), published intercept, named (X without friendly), reluctance."""
    k = X.shape[1]
    keep = np.r_[0, 2:k]
    N = X[:, keep]
    w = np.r_[np.full(k, 1 / SD**2), 1 / 4, np.full(k - 1, 1 / SD**2), 1 / 25]
    w[[0, 1, k + 1]] = 1 / 25
    P = pub == 1

    def goal(b):
        s, r, n = expit(X @ b[:k]), expit(b[k] + b[-1] * f), expit(N @ b[k + 1:-1] + b[-1] * f)
        p = np.clip(s * r, 1e-12, 1 - 1e-12)
        ll = np.where(P, np.log(p) + np.where(named == 1, np.log(n + 1e-300), np.log1p(-np.clip(n, 0, 1 - 1e-15))), np.log1p(-p))
        c = np.where(P, 1, -p / (1 - p))
        ds, dr, dn = c * (1 - s), c * (1 - r), np.where(P, named - n, 0)
        return -ll.sum() + .5 * (w * b) @ b, -np.r_[X.T @ ds, dr.sum(), N.T @ dn, f @ (dr + dn)] + w * b

    b, se = solve(goal, 2 * k + 1, w)
    return b[-1] / se[-1], b[1] / se[1]


def one(job):
    size, world, special, i = job
    key = [2026, list(SIZES).index(size), list(WORLDS).index(world), int(special * 10), i]
    a, v, f, pub, named, G, V = simulate(np.random.default_rng(key), size, world, special)
    X, P = design(a, v, f, G, V), pub == 1
    rel, vis = staged(X, f, pub, named)
    return dict(size=size, world=world, special=special, pairs=len(a), published=int(P.sum()), friendly=int(f.sum()), friendly_published=int(f[P].sum()),
                z_silence=logit(X, pub), z_naming=logit(X[P], named[P]), z_reluctance=rel, z_visibility=vis)


if __name__ == "__main__":
    jobs = [(s, w, k, i) for s in SIZES for w in WORLDS for k in (0, .7) for i in range(N_SIM if s != "5x groups" else N_SIM // 2)]
    with Pool() as pool:
        d = pd.DataFrame(pool.map(one, jobs, chunksize=4))
    Z = ["z_silence", "z_naming", "z_reluctance", "z_visibility"]
    out = d.groupby(["size", "world", "special"], sort=False)
    t = out[["pairs", "published", "friendly", "friendly_published"]].mean().round(1)
    t["runs"] = out.size()
    for z in Z:
        t[z.replace("z_", "found_")] = out[z].apply(lambda x: (x < -1.96).mean()).round(3)
    t.to_csv(ART / "vendor_trial.csv")
    print(t.to_string())
