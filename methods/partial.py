"""Models for a yes/no record whose zeros pool "nothing was done" with "it was done and not recorded".

strategic  Nieman (2018), strategic logit with partial observability; with link="probit", Nieman (2015).
           Player 1 acts or not, expecting player 2 to catch it with probability p. P(record) = p * q, where
           p = F(caught) and q = F(p * act_caught + (1 - p) * act_hidden - no_act).
split      split-population logit, the papers' comparison model: P(record) = F(aware) * F(respond), no anticipation.
logit      ordinary logit.

A specification is a list of design matrices, one per equation, in the order of EQUATIONS. Errors are clustered.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit

EQUATIONS = {"strategic": ("no_act", "act_caught", "act_hidden", "caught"), "split": ("aware", "respond"), "logit": ("all",)}
R2 = np.sqrt(2)


def parts(model: str, link: str, X: list, b: np.ndarray):
    """P(record), its derivative by each linear index, and the two stage probabilities."""
    cut = np.cumsum([x.shape[1] for x in X])[:-1]
    z = [x @ v for x, v in zip(X, np.split(b, cut))]
    if model == "logit":
        p = expit(z[0])
        return p, [p * (1 - p)], (p, p)
    if model == "split":
        a, r = expit(z[0]), expit(z[1])
        return a * r, [a * (1 - a) * r, a * r * (1 - r)], (a, r)
    l, u, h, g = z
    if link == "logit":
        p = expit(g)
        q = expit(p * u + (1 - p) * h - l)
        f = q * (1 - q)
        return p * q, [-p * f, p * f * p, p * f * (1 - p), p * (1 - p) * (q + p * f * (u - h))], (q, p)
    p, dp = stats.norm.cdf(g / R2), stats.norm.pdf(g / R2) / R2
    s, m = np.sqrt(p**2 + (1 - p) ** 2 + 1), p * u + (1 - p) * h - l
    q, f = stats.norm.cdf(m / s), stats.norm.pdf(m / s)
    dz = (u - h) / s - m * (2 * p - 1) / s**3
    return p * q, [-p * f / s, p * f * p / s, p * f * (1 - p) / s, dp * (q + p * f * dz)], (q, p)


def scores(b, model, link, X, y):
    P, d, _ = parts(model, link, X, b)
    P = np.clip(P, 1e-12, 1 - 1e-12)
    w = np.where(y == 1, 1 / P, -1 / (1 - P))
    return np.where(y == 1, np.log(P), np.log1p(-P)), np.hstack([x * (w * k)[:, None] for x, k in zip(X, d)])


def fit(model: str, X: list, y: np.ndarray, groups: np.ndarray | None = None, link: str = "logit", prior: np.ndarray | None = None, starts=10, seed=2026, first=None) -> dict:
    """prior: standard deviation of a normal prior per coefficient (None for plain maximum likelihood)."""
    k = sum(x.shape[1] for x in X)
    w = np.zeros(k) if prior is None else 1 / np.asarray(prior, float) ** 2

    def goal(b):
        ll, s = scores(b, model, link, X, y)
        return -ll.sum() + .5 * (w * b * b).sum(), -s.sum(0) + w * b

    rng = np.random.default_rng(seed)
    tries = [np.zeros(k) if first is None else np.asarray(first, float)] + [rng.normal(0, 1, k) for _ in range(starts - 1)]
    runs = [minimize(goal, b, jac=True, method="BFGS", options={"gtol": 1e-5, "maxiter": 2000}) for b in tries]
    best = min(runs, key=lambda r: r.fun)
    b, e = best.x, 1e-5
    H = np.array([(goal(b + e * v)[1] - goal(b - e * v)[1]) / (2 * e) for v in np.eye(k)])
    H = (H + H.T) / 2
    ll, s = scores(b, model, link, X, y)
    sound = np.linalg.eigvalsh(H).min() > 1e-6 and np.abs(goal(b)[1]).max() < 1e-2
    V = np.linalg.pinv(H)
    plain = V.copy()
    if groups is not None:
        c = np.unique(groups, return_inverse=True)[1]
        S = np.zeros((c.max() + 1, k))
        np.add.at(S, c, s)
        V = V @ (S.T @ S) @ V * len(S) / (len(S) - 1)
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    return {"b": b, "se": se, "se_plain": np.sqrt(np.clip(np.diag(plain), 0, None)), "V": V, "ll": ll.sum(), "ll_i": ll, "sound": bool(sound), "k": k,
            "agree": int(sum(r.fun - best.fun < 1e-3 for r in runs)), "P": parts(model, link, X, b)}


def vuong(a: dict, b: dict, groups: np.ndarray) -> tuple[float, float]:
    """Vuong test of a against b with Schwarz's correction; differences summed within clusters. Positive favours a."""
    n = len(a["ll_i"])
    d = a["ll_i"] - b["ll_i"] - (a["k"] - b["k"]) / 2 * np.log(n) / n
    c = np.unique(groups, return_inverse=True)[1]
    t = np.bincount(c, d - d.mean())
    z = d.sum() / np.sqrt((t**2).sum() * len(t) / (len(t) - 1))
    return float(z), float(2 * stats.norm.sf(abs(z)))


def prior_for(columns: list, on: bool) -> np.ndarray | None:
    """Weak prior: SD 5 on constants, 2.5 on slopes (variables standardised or 0/1)."""
    return np.array([5.0 if v == "const" else 2.5 for e in columns for v in e]) if on else None


def _one(job):
    model, X, groups, truth, prior, seed = job
    rng = np.random.default_rng(seed)
    y = (rng.random(len(X[0])) < parts(model, "logit", X, truth)[0]).astype(int)
    f = fit(model, X, y, groups, prior=prior, starts=4, seed=seed, first=truth)
    return f["b"], f["se"], f["sound"], y.sum()


def trial(model: str, columns: list, X: list, groups: np.ndarray, truth: np.ndarray, right: int, wrong: int, prior: np.ndarray | None, pool, draws=200) -> dict:
    """Simulate from known effects on real covariates. right: the coefficient that does the work; wrong: the same variable on the other side (true value 0)."""
    out = pool.map(_one, [(model, X, groups, truth, prior, 2026 + i) for i in range(draws)])
    b, se = np.array([o[0] for o in out]), np.array([o[1] for o in out])
    ok = np.array([o[2] for o in out]) & (np.abs(b).max(1) < 50)
    z = np.divide(b, se, out=np.zeros_like(b), where=se > 0)
    inside = np.abs(b - truth) <= 1.96 * se
    sig = (np.abs(z) > 1.96) & ok[:, None]
    r = {"events": np.mean([o[3] for o in out]), "usable_fits": ok.mean(), "median_right": np.median(b[:, right]), "truth_right": truth[right], "covers_right": (inside[:, right] & ok).mean(), "covers_wrong": (inside[:, wrong] & ok).mean(),
         "right_side_found": (sig[:, right] & (np.sign(b[:, right]) == np.sign(truth[right]))).mean(), "wrong_side_blamed": sig[:, wrong].mean()}
    r["passes"] = bool(min(r["covers_right"], r["covers_wrong"]) >= .9 and r["wrong_side_blamed"] <= .1 and r["right_side_found"] >= .5)
    return r


def calibrate(model: str, X: list, b: np.ndarray, at: int, rate: float) -> np.ndarray:
    """Set constant number `at` so that the mean probability of a record equals `rate`, the others fixed."""
    grid = np.linspace(-12, 12, 2401)
    v = [abs(parts(model, "logit", X, np.r_[b[:at], g, b[at + 1:]])[0].mean() - rate) for g in grid]
    return np.r_[b[:at], grid[int(np.argmin(v))], b[at + 1:]]


def shift(model: str, columns: list, X: list, f: dict, var: str) -> dict:
    """Average change in P(record), and in each stage, when `var` rises by one (0 to 1 if binary), with delta-method errors."""
    def effect(b):
        lo, hi = [], []
        for e, x in zip(columns, X):
            a, c = x.copy(), x.copy()
            if var in e:
                j = e.index(var)
                binary = set(np.unique(x[:, j])) <= {0.0, 1.0}
                a[:, j], c[:, j] = (0, 1) if binary else (x[:, j], x[:, j] + 1)
            lo.append(a); hi.append(c)
        A, B = parts(model, "logit", lo, b), parts(model, "logit", hi, b)
        return np.array([(B[0] - A[0]).mean(), (B[2][0] - A[2][0]).mean(), (B[2][1] - A[2][1]).mean()])
    b, k = f["b"], f["k"]
    J = np.array([(effect(b + 1e-5 * v) - effect(b - 1e-5 * v)) / 2e-5 for v in np.eye(k)]).T
    e, se = effect(b), np.sqrt(np.clip(np.diag(J @ f["V"] @ J.T), 0, None))
    return {"record": e[0], "record_p": 2 * stats.norm.sf(abs(e[0] / se[0])) if se[0] else np.nan, "stage1": e[1], "stage1_p": 2 * stats.norm.sf(abs(e[1] / se[1])) if se[1] else np.nan,
            "stage2": e[2], "stage2_p": 2 * stats.norm.sf(abs(e[2] / se[2])) if se[2] else np.nan}


def study(name: str, model: str, d, y: str, columns: list, plain: list, group: str, focus: list, truths: dict, rate_at: int, pool) -> tuple[list, list]:
    """The whole exercise for one application: trial on simulated data, then estimates beside an ordinary logit.

    truths: {focus variable: [(label, starting coefficient vector, index of the working coefficient, index of the idle one)]}
    """
    X, yy, g = [d[e].to_numpy(float) for e in columns], d[y].to_numpy(int), d[group].to_numpy()
    tr, es = [], []
    for var, cases in truths.items():
        for label, b, right, wrong in cases:
            b = calibrate(model, X, np.asarray(b, float), rate_at, yy.mean())
            for on in (False, True):
                tr.append({"application": name, "variable": var, "works_through": label, "prior": "weak" if on else "none", "n": len(d), "clusters": d[group].nunique(), **trial(model, columns, X, g, b, right, wrong, prior_for(columns, on), pool)})
    base = fit("logit", [d[plain].to_numpy(float)], yy, g, starts=2)
    for on in (None, False, True):
        m, c, x = ("logit", [plain], [d[plain].to_numpy(float)]) if on is None else (model, columns, X)
        f = base if on is None else fit(m, x, yy, g, prior=prior_for(columns, on), starts=40)
        z, p = (np.nan, np.nan) if on is None else vuong(f, base, g)
        names = [(q, v) for q, e in zip(EQUATIONS[m], c) for v in e]
        head = {"application": name, "model": m, "prior": "weak" if on else "none", "n": len(d), "events": int(yy.sum()), "log_likelihood": f["ll"], "sound": f["sound"], "starts_agreeing": f["agree"], "vuong_against_logit": z, "vuong_p": p}
        es += [{**head, "equation": q, "term": v, "b": b, "se": s, "p": 2 * stats.norm.sf(abs(b / s)) if s else np.nan} for (q, v), b, s in zip(names, f["b"], f["se"])]
        for v in focus:
            r = shift(m, c, x, f, v)
            es += [{**head, "equation": f"average change in {k}", "term": v, "b": r[k], "se": np.nan, "p": r[f"{k}_p"]} for k in (("record",) if on is None else ("record", "stage1", "stage2"))]
    return tr, es
