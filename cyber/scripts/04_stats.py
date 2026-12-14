"""Inferential tests for cyber-dyad pair dynamics.

Tests run:
  1. Chi-square goodness-of-fit: observed dynamic distribution vs uniform 1/3.
  2. Within-dyad permutation null: shuffle severity values within each dyad,
     recompute dynamic_strict, repeat. Compares observed escalation /
     de-escalation / TFT shares to the bunching-induced null. This is the
     defensible test given that 91% of incidents sit at severity 2-4.
  3. Chi-square independence: dynamic × initiator_changed; dynamic × period.
  4. Multinomial logit:
       dynamic_strict ~ severity_t + initiator_changed + log1p(days_between)
                       + top-dyad dummies
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
ART = Path(__file__).resolve().parents[1] / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(2026)
N_PERM = 10_000


def header(title: str) -> None:
    print(f"\n{'='*8} {title} {'='*8}")


def chi2_uniform(counts: pd.Series) -> tuple[float, float]:
    n = counts.sum()
    expected = np.full(len(counts), n / len(counts))
    chi2, p = stats.chisquare(f_obs=counts.values, f_exp=expected)
    return float(chi2), float(p)


def classify_strict(delta: np.ndarray) -> np.ndarray:
    out = np.where(delta > 0, "escalation",
                    np.where(delta < 0, "de_escalation", "tit_for_tat"))
    return out


def permutation_null(p: pd.DataFrame, n_perm: int = N_PERM) -> dict:
    """Within each dyad, shuffle the severity vector across its incidents and
    recompute dynamic_strict over the same incident order. Yields the null
    distribution of (TFT%, esc%, de-esc%) you'd expect from random pairing
    given each dyad's empirical severity distribution.
    """
    by_dyad_idx = {d: g.index.to_numpy() for d, g in p.groupby("dyad", sort=False)}
    sev = p["severity_t"].to_numpy().copy()
    sev1 = p["severity_t1"].to_numpy().copy()

    # For permutation we need the underlying *incident* severity sequence per
    # dyad, not the already-paired columns. Reconstruct it: severity_t for all
    # rows of the dyad, plus the final severity_t1 of the last row.
    null_tft, null_esc, null_dee = [], [], []
    for _ in range(n_perm):
        deltas = np.empty(len(p), dtype=float)
        for d, idx in by_dyad_idx.items():
            # incident severity series in original order
            sub_sev_t = sev[idx]
            sub_sev_t1 = sev1[idx]
            # incident sequence = [sub_sev_t[0], sub_sev_t[1], ..., sub_sev_t1[-1]]
            seq = np.concatenate([sub_sev_t, sub_sev_t1[-1:]])
            shuffled = RNG.permutation(seq)
            deltas[idx] = shuffled[1:] - shuffled[:-1]
        cats = classify_strict(deltas)
        n = len(cats)
        null_tft.append((cats == "tit_for_tat").sum() / n)
        null_esc.append((cats == "escalation").sum() / n)
        null_dee.append((cats == "de_escalation").sum() / n)

    obs_tft = (p["dynamic_strict"] == "tit_for_tat").mean()
    obs_esc = (p["dynamic_strict"] == "escalation").mean()
    obs_dee = (p["dynamic_strict"] == "de_escalation").mean()

    def two_sided_p(obs: float, null: list[float]) -> float:
        null_arr = np.asarray(null)
        center = null_arr.mean()
        return float((np.abs(null_arr - center) >= abs(obs - center)).mean())

    return {
        "obs_tft": float(obs_tft), "null_tft_mean": float(np.mean(null_tft)),
        "null_tft_p": two_sided_p(obs_tft, null_tft),
        "obs_esc": float(obs_esc), "null_esc_mean": float(np.mean(null_esc)),
        "null_esc_p": two_sided_p(obs_esc, null_esc),
        "obs_dee": float(obs_dee), "null_dee_mean": float(np.mean(null_dee)),
        "null_dee_p": two_sided_p(obs_dee, null_dee),
        "n_perm": n_perm,
    }


def main() -> None:
    p = pd.read_csv(PROC / "dcid_v2_pairs_enriched.csv", parse_dates=["start_t", "start_t1"])

    header("1. Chi-square goodness-of-fit vs uniform (1/3 each)")
    for label, col in [("strict, all pairs", "dynamic_strict"),
                        ("binned, all pairs", "dynamic_binned"),
                        ("strict, initiator-changed only",
                         ("dynamic_strict", "init_changed_subset"))]:
        if isinstance(col, tuple):
            colname, _ = col
            sub = p[p["initiator_change_known"] & p["initiator_changed"]]
            counts = sub[colname].value_counts()
        else:
            counts = p[col].value_counts()
        chi2, pval = chi2_uniform(counts)
        print(f"  {label}: n={counts.sum()}  chi2={chi2:.2f}  p={pval:.4g}")
        print(f"    {dict(counts)}")

    header("2. Within-dyad permutation null (strict, all pairs)")
    res = permutation_null(p)
    print(f"  n_perm = {res['n_perm']}")
    print(f"  TFT     observed {res['obs_tft']:.3f}  null mean {res['null_tft_mean']:.3f}  two-sided p={res['null_tft_p']:.4g}")
    print(f"  esc     observed {res['obs_esc']:.3f}  null mean {res['null_esc_mean']:.3f}  two-sided p={res['null_esc_p']:.4g}")
    print(f"  de-esc  observed {res['obs_dee']:.3f}  null mean {res['null_dee_mean']:.3f}  two-sided p={res['null_dee_p']:.4g}")
    pd.DataFrame([res]).to_csv(ART / "permutation_null.csv", index=False)

    header("3a. Chi-square independence: dynamic × initiator_changed (strict)")
    known = p[p["initiator_change_known"]]
    ct = pd.crosstab(known["initiator_changed"], known["dynamic_strict"])
    chi2, pval, dof, _ = stats.chi2_contingency(ct.values)
    print(ct.to_string())
    print(f"  chi2={chi2:.3f}  dof={dof}  p={pval:.4g}")

    header("3b. Chi-square independence: dynamic × period (strict)")
    ct = pd.crosstab(p["period"], p["dynamic_strict"])
    chi2, pval, dof, _ = stats.chi2_contingency(ct.values)
    print(ct.to_string())
    print(f"  chi2={chi2:.3f}  dof={dof}  p={pval:.4g}")

    header("4. Multinomial logit: dynamic_strict ~ severity_t + init_changed + log1p(days) + top-dyad FE")
    mp = p[p["initiator_change_known"]].copy()
    mp["init_changed_int"] = mp["initiator_changed"].astype(int)
    mp["log_days"] = np.log1p(mp["days_between"].clip(lower=0))
    # Encode DV: 0=de_escalation, 1=tit_for_tat, 2=escalation (TFT as baseline)
    code = {"de_escalation": 0, "tit_for_tat": 1, "escalation": 2}
    mp["y"] = mp["dynamic_strict"].map(code).astype(int)
    print(f"  DV coding: {code}  (baseline category in mnlogit is the lowest = de_escalation)")
    top_dyads = ["2710", "2365", "731732", "365369", "2630", "630666"]
    for d in top_dyads:
        mp[f"d_{d}"] = (mp["dyad"].astype(str) == d).astype(int)
    formula = "y ~ severity_t + init_changed_int + log_days + " + " + ".join(f"d_{d}" for d in top_dyads)
    model = smf.mnlogit(formula, data=mp).fit(disp=False, method="newton", maxiter=200)
    print(model.summary())
    with open(ART / "mnlogit_summary.txt", "w") as fh:
        fh.write(str(model.summary()))


if __name__ == "__main__":
    main()
