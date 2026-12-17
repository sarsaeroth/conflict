"""Shared by steps 22 and 23: a negative binomial model for counts known only by range, and a test against made-up variables that cluster on the map as the real one does."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import nbinom

LOW, HIGH = np.array([0, 1, 100, 500, 1000]), np.array([0, 99, 499, 999, np.inf])  # class 0 is 'none identified'


def prob(lo, hi, eta, alpha):
    """Chance that a negative binomial count with log mean eta and variance mu + alpha mu^2 lies in lo..hi."""
    size = 1 / alpha
    p = size / (size + np.exp(np.clip(eta, -30, 30)))
    up = np.where(np.isinf(hi), 1.0, nbinom.cdf(np.where(np.isinf(hi), 0, hi), size, p))
    dn = np.where(lo > 0, nbinom.cdf(np.maximum(lo - 1, 0), size, p), 0.0)
    tail = np.where(np.isinf(hi), nbinom.sf(np.maximum(lo - 1, 0), size, p), up - dn)
    return np.clip(tail, 1e-300, 1)


def slope(lo, hi, eta, alpha, h=1e-4):
    return (np.log(prob(lo, hi, eta + h, alpha)) - np.log(prob(lo, hi, eta - h, alpha))) / (2 * h)


def fit(X, lo, hi, start=None):
    """Maximum likelihood. Returns coefficients, alpha, log likelihood."""
    k = X.shape[1]

    def f(t):
        a = np.exp(np.clip(t[k], -6, 6))
        eta = X @ t[:k]
        ll = np.log(prob(lo, hi, eta, a))
        g = X.T @ slope(lo, hi, eta, a)
        h = 1e-4
        ga = (np.log(prob(lo, hi, eta, a * np.exp(h))) - np.log(prob(lo, hi, eta, a * np.exp(-h)))).sum() / (2 * h)
        return -ll.sum(), -np.r_[g, ga]

    if start is None:
        mid = np.where(hi == 0, 0.3, np.where(np.isinf(hi), 2 * np.maximum(lo, 1), (lo + np.where(np.isinf(hi), 0, hi)) / 2))
        start = np.r_[np.linalg.lstsq(X, np.log(mid), rcond=None)[0], 0.7]
    r = minimize(f, start, jac=True, method="BFGS", options={"maxiter": 500, "gtol": 1e-4})
    return r.x[:k], float(np.exp(np.clip(r.x[k], -6, 6))), -r.fun, r.x


def info(eta, alpha):
    """Expected information per country about its log mean, over the five classes."""
    w = np.zeros(len(eta))
    for a, b in zip(LOW, HIGH):
        lo, hi = np.full(len(eta), a, float), np.full(len(eta), b, float)
        w += prob(lo, hi, eta, alpha) * slope(lo, hi, eta, alpha) ** 2
    return w


def kilometres(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    c = np.sin(la)[:, None] * np.sin(la) + np.cos(la)[:, None] * np.cos(la) * np.cos(lo[:, None] - lo)
    return 6371 * np.arccos(np.clip(c, -1, 1))


def clustering(x, Z, D):
    """Share and range (km) of map clustering in x after controls Z, by restricted maximum likelihood on a grid."""
    Q = np.linalg.svd(Z, full_matrices=True)[0][:, np.linalg.matrix_rank(Z):]
    y, best = Q.T @ x, (np.inf, 0.0, 1000.0)
    for L in (500, 1000, 2000, 4000, 8000):
        K = Q.T @ np.exp(-D / L) @ Q
        e, V = np.linalg.eigh(K)
        u = (V.T @ y) ** 2
        for s in (0, 0.2, 0.4, 0.6, 0.8, 0.95):
            v = s * e + (1 - s)
            nll = len(y) * np.log((u / v).mean()) + np.log(v).sum()
            if nll < best[0] - 1e-9:
                best = (nll, s, float(L))
    return best[1], best[2]


def noise(share, L, D, n, rng):
    C = np.linalg.cholesky(share * np.exp(-D / L) + (1 - share) * np.eye(len(D)) + 1e-9 * np.eye(len(D)))
    return C @ rng.standard_normal((len(D), n))


def score_test(x, Z, lo, hi, D, n, rng, null=None):
    """z of x added to Z, its ordinary p-value's statistic, and the p-value against n made-up variables."""
    b, a, _, _ = null or fit(Z, lo, hi)
    eta = Z @ b
    s, w = slope(lo, hi, eta, a), info(eta, a)
    H = np.linalg.pinv(Z.T @ (Z * w[:, None])) @ (Z * w[:, None]).T

    def z(V):
        R = V - Z @ (H @ V)
        return (R * s[:, None]).sum(0) / np.sqrt((R ** 2 * w[:, None]).sum(0))

    share, L = clustering(x, Z, D)
    obs = float(z(x[:, None])[0])
    fake = z(noise(share, L, D, n, rng))
    return {"z": obs, "p": float((1 + (np.abs(fake) >= abs(obs)).sum()) / (n + 1)), "cluster_share": share, "cluster_km": L, "noise_sd": float(fake.std())}
