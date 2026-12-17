"""Drafting step 14: checks on step 13, and whether payments work less well the higher they are.

Added after the results of step 13 were seen: the planted-effect trial tests the method, the ceiling test follows a question from the user.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
s13 = importlib.import_module("13_bonus_tests")


def main() -> None:
    rng = np.random.default_rng(2026)
    r, pay, _, y = s13.load()
    v, x = y["volunteers"][s13.MONTHS].to_numpy(), s13.window(pay, 2, 7)
    mu = s13.null_fit(v)
    b, se = s13.ppml(v, [x])
    n, m = v.shape
    X = np.column_stack([x.ravel(), np.kron(np.eye(n), np.ones((m, 1))), np.kron(np.ones((n, 1)), np.eye(m))[:, 1:]])
    g = sm.GLM(v.ravel(), X, family=sm.families.Poisson()).fit()
    assert abs(g.params[0] - b[0]) < 1e-5, (g.params[0], b[0])
    # Real residuals move between regions as whole histories, so the noise keeps its size and its drift; then an effect is planted.
    ratio, rows = v / mu, []
    for planted in (0, .1, .2, .3, .5):
        est = []
        for _ in range(400):
            base = mu * ratio[rng.permutation(n)] * np.exp(planted * s13.sweep(x, mu))
            bb, ss = s13.ppml(rng.poisson(base), [x])
            est.append((bb[0], bb[0] / ss[0] > 1.96, abs(bb[0] / ss[0]) > 1.96))
        e = np.array(est, dtype=float)
        rows.append((planted, e[:, 0].mean(), e[:, 0].std(), e[:, 1].mean(), e[:, 2].mean()))
    t = pd.DataFrame(rows, columns=["planted", "mean_estimate", "spread", "found_positive", "found_either_sign"]).round(3)
    t.to_csv(s13.ART / "russia_bonus_trial.csv", index=False)
    print(t.to_string(index=False))
    out = []
    for limit in (800_000, 1_000_000, 1_500_000):
        k = np.log(limit)
        low, high = (s13.window(f, 2, 7) for f in (pay.clip(upper=k), (pay - k).clip(lower=0)))
        b, se = s13.ppml(v, [low, high])
        out += [(limit, side, b[i], b[i] - 1.96 * se[i], b[i] + 1.96 * se[i]) for i, side in enumerate(("below", "above"))]
    c = pd.DataFrame(out, columns=["total_payment_rubles", "side", "elasticity", "low", "high"]).round(3)
    c.to_csv(s13.ART / "russia_bonus_ceiling.csv", index=False)
    print(c.to_string(index=False))


if __name__ == "__main__":
    main()
