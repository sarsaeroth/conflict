"""Trade step 08: did trade rise before a state joined the WTO, and what happened after?

Step 07 gave two answers for the WTO era that disagree: comparing across all decades,
pairs of members trade about 50% more after 2005; comparing only within 1995-2025, a pair
becoming 'both members' shows no rise at all. The first comparison leans on what a pair
did decades earlier and on the few states still outside (many of them under sanctions).
This step looks directly at the pairs that changed status.

For every directed pair that became 'both members' between 1996 and 2020 because one side
joined, it follows log imports from eight years before to ten years after, against pairs
that were both members throughout 1988-2025, with an effect for every pair and year and
the log product of GDPs, a trade agreement and joint EU membership held constant; errors
clustered by pair. The year before joining is the reference.
- lead-up test: are years -8 to -2 jointly different from the reference (trade already
  rising before accession, e.g. from reforms made in order to join)?
- after: mean of years 0-4 and of years 5-10 against the reference.
The same is run without China as the joiner, since China (2001) is the largest case.

Writes artifacts/wto_joining_curve.csv and wto_joining_tests.csv.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
PROC, ART = ROOT / "data" / "processed", ROOT / "artifacts"
LO, HI = -8, 10
CONTROLS = ["log_gdp_product", "fta", "eu_both"]


def prepare() -> pd.DataFrame:
    f = PROC / "wto_panel.parquet"
    d = pd.read_parquet(f) if f.exists() else importlib.import_module("07_wto_extension").build()
    d = d[d["year"] >= 1988].copy()
    g = d.groupby("pair")
    d["ever_out"] = g["both_in"].transform("min") == 0
    first_in = d[d["both_in"] == 1].groupby("pair")["year"].min().rename("switch")
    d = d.merge(first_in, on="pair", how="left")
    seen_before = d[d["year"] < d["switch"]].groupby("pair").size().rename("n_before")
    d = d.merge(seen_before, on="pair", how="left")
    d["group"] = np.where(~d["ever_out"], "always", np.where(d["switch"].between(1996, 2020) & (d["n_before"] >= 3), "joined", "other"))
    d = d[d["group"] != "other"]
    # after the switch a pair must stay both-in (no leavers in this period); drop the few that do not
    bad = d[(d["group"] == "joined") & (d["year"] >= d["switch"]) & (d["both_in"] == 0)]["pair"].unique()
    d = d[~d["pair"].isin(bad)]
    d["rel"] = np.where(d["group"] == "joined", (d["year"] - d["switch"]).clip(LO - 1, HI + 1), np.nan)
    return d


def fit(d: pd.DataFrame, label: str) -> tuple[pd.DataFrame, dict]:
    step07 = importlib.import_module("07_wto_extension")
    rels = [r for r in range(LO - 1, HI + 2) if r != -1]
    d = d.copy()
    for r in rels:
        d[f"r{r}"] = (d["rel"] == r).astype(float)
    xs = [f"r{r}" for r in rels] + CONTROLS
    s = d.dropna(subset=["log_imports"] + CONTROLS)
    s = s[s.groupby("pair")["year"].transform("size") > 1]
    M = s[["log_imports"] + xs].to_numpy(float)
    kp, ky = pd.factorize(s["pair"])[0], pd.factorize(s["year"])[0]
    for _ in range(100):
        before = M[:, 0].copy()
        for k in (kp, ky):
            n = np.bincount(k)
            for j in range(M.shape[1]):
                M[:, j] -= (np.bincount(k, M[:, j]) / n)[k]
        if np.abs(M[:, 0] - before).max() < 1e-9:
            break
    m = sm.OLS(M[:, 0], M[:, 1:]).fit(cov_type="cluster", cov_kwds={"groups": kp})
    ci = m.conf_int()
    idx = {r: j for j, r in enumerate(rels)}
    curve = pd.DataFrame([{"sample": label, "years_from_joining": r, "coef": m.params[idx[r]], "ci_low": ci[idx[r]][0], "ci_high": ci[idx[r]][1]} for r in rels]
                         + [{"sample": label, "years_from_joining": -1, "coef": 0.0, "ci_low": 0.0, "ci_high": 0.0}]).sort_values("years_from_joining")
    R = np.zeros((len(range(LO, -1)), len(m.params)))
    for j, r in enumerate(range(LO, -1)):
        R[j, idx[r]] = 1
    pre = m.wald_test(R, scalar=True, use_f=False)

    def mean_of(a: int, b: int) -> tuple[float, float, float, float]:
        c = np.zeros(len(m.params))
        for r in range(a, b + 1):
            c[idx[r]] = 1 / (b - a + 1)
        t = m.t_test(c)
        return float(t.effect[0]), float(t.conf_int()[0][0]), float(t.conf_int()[0][1]), float(t.pvalue)

    e, lo, hi, p = mean_of(LO, -2)
    row = {"sample": label, "lead_up_joint_p": float(pre.pvalue), "years_-8_to_-2_vs_year_-1": e, "lead_ci_low": lo, "lead_ci_high": hi, "lead_mean_p": p}
    for a, b, nm in ((0, 4, "years_0_to_4"), (5, 10, "years_5_to_10")):
        e, lo, hi, p = mean_of(a, b)
        row.update({nm: e, f"{nm}_ci_low": lo, f"{nm}_ci_high": hi, f"{nm}_p": p, f"{nm}_pct": 100 * (np.exp(e) - 1)})
    row.update({"pairs_joined": int(s.loc[s["group"] == "joined", "pair"].nunique()), "pairs_always_members": int(s.loc[s["group"] == "always", "pair"].nunique()), "rows": len(s)})
    return curve, row


def main() -> None:
    d = prepare()
    joiner_is_china = d["pair"].str.contains("CHN") & (d["switch"] == 2001)
    curves, rows = [], []
    for label, s in (("all joiners 1996-2020", d), ("without China's accession", d[~((d["group"] == "joined") & joiner_is_china)])):
        c, r = fit(s, label)
        curves.append(c); rows.append(r)
    pd.concat(curves, ignore_index=True).to_csv(ART / "wto_joining_curve.csv", index=False)
    t = pd.DataFrame(rows)
    t.to_csv(ART / "wto_joining_tests.csv", index=False)
    print(t.round(3).T.to_string())
    print("\n" + curves[0].round(3).to_string(index=False))
    print("\nSwitch years:", d[d["group"] == "joined"].drop_duplicates("pair")["switch"].value_counts().sort_index().astype(int).to_dict())
    print("""
Caveats
- Coverage: pairs with positive recorded imports; a pair needs three recorded years before
  the switch. Joiners are mostly transition and developing economies.
- Coding: formal membership from CEPII; accession dated to the calendar year.
- Design: joiners are compared with pairs that were members throughout, which are older,
  richer trading relationships. Accession follows years of negotiation and reform, so a
  rise before joining is expected and is part of what membership does; a flat line after
  joining means entry itself added nothing further, not that the WTO did nothing.
- Unobservable: the reforms and tariff cuts made in order to join, and their timing.""")


if __name__ == "__main__":
    main()
