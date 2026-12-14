"""P2 step 4: the core question. Do the GDP ratio and the military-spending ratio predict
who wins an interstate war?

Every model is oriented by who started the war: the outcome is "the initiator won" and each
ratio is initiator over target, measured the year before the war. COW's own side label is
not neutral (side 1 is the winner in nearly every war) and is never used.

1. Stronger side wins: share and exact binomial test, per indicator, on each indicator's own
   sample and on the wars where both GDP and military spending are measured.
2. Logit of "initiator won" on the log ratio, one indicator at a time and GDP with military
   spending together. The intercept is the initiator's chance at parity.
3. Robustness of the GDP and military-spending results: GDP observed (not interpolated)
   only; two-state wars only; without the world wars; counting undecided wars as the
   initiator not winning; by era; and the range of the estimate with any one war left out.

Reads data/processed/war_sides.csv.
Writes artifacts/core_stronger_side.csv, core_models.csv, core_robustness.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC, ART = ROOT / "data" / "processed", ROOT / "artifacts"
NAMES = {"gdp": "GDP", "milex": "military spending", "milper": "military personnel", "pec": "energy consumption",
         "irst": "iron and steel", "tpop": "population", "cinc": "CINC composite"}
VARIANTS = {"milex5": "military spending, five-year pre-war average", "milex_per_soldier": "military spending per soldier",
            "milex_burden": "military spending as a share of GDP",
            "milex_ppp25": "military spending at purchasing power (income elasticity 0.25)",
            "milex_ppp100": "military spending in units of own average income"}
ERAS = [(1816, 1913, "1816-1913"), (1914, 1945, "1914-1945"), (1946, 2026, "1946-2020")]
WORLD_WARS = ("World War I", "World War II")


def load(include_ongoing: bool = False) -> pd.DataFrame:
    """Finished wars. Wars still being fought have no outcome and no final length, so they
    are left out of every test and only described (step 10)."""
    s = pd.read_csv(PROC / "war_sides.csv", parse_dates=["start_date", "end_date"])
    if not include_ongoing:
        s = s[~s["ongoing"]].reset_index(drop=True)
    s["decided"] = s["result"].isin(["initiator wins", "target wins"])
    s["init_won"] = (s["result"] == "initiator wins").astype(float)
    s["era"] = ""
    for lo, hi, name in ERAS:
        s.loc[s["start_year"].between(lo, hi), "era"] = name
    return s


def stronger(d: pd.DataFrame, ind: str, sample: str) -> dict:
    x = d[f"{ind}_init_logratio"].dropna()
    x = x[x != 0]
    won = ((x > 0) == (d.loc[x.index, "init_won"] == 1))
    k, n = int(won.sum()), len(won)
    ci = stats.binomtest(k, n).proportion_ci() if n else None
    return {"indicator": NAMES[ind], "sample": sample, "n_wars": n, "stronger_side_won": k,
            "share": k / n if n else np.nan, "ci_low": ci.low if n else np.nan, "ci_high": ci.high if n else np.nan,
            "p": stats.binomtest(k, n, 0.5).pvalue if n else np.nan}


def logit(d: pd.DataFrame, inds: list[str], label: str, sample: str) -> list[dict]:
    """Odds ratios are per doubling of the initiator's advantage."""
    cols = [f"{i}_init_logratio" for i in inds]
    d = d.dropna(subset=cols)
    X = sm.add_constant(d[cols] / np.log(2))
    try:
        fit = sm.Logit(d["init_won"], X).fit(disp=0)
    except Exception as e:  # perfect separation in a small subsample
        return [{"model": label, "sample": sample, "term": NAMES[i], "n_wars": len(d), "note": type(e).__name__} for i in inds]
    ci = fit.conf_int()
    rows = [{"model": label, "sample": sample, "term": "initiator's chance at parity", "n_wars": len(d),
             "estimate": 1 / (1 + np.exp(-fit.params["const"])),
             "ci_low": 1 / (1 + np.exp(-ci.loc["const", 0])), "ci_high": 1 / (1 + np.exp(-ci.loc["const", 1])),
             "p": fit.pvalues["const"]}]
    for i, c in zip(inds, cols):
        rows.append({"model": label, "sample": sample, "term": f"{NAMES[i]}: odds ratio per doubling", "n_wars": len(d),
                     "estimate": np.exp(fit.params[c]), "ci_low": np.exp(ci.loc[c, 0]), "ci_high": np.exp(ci.loc[c, 1]),
                     "p": fit.pvalues[c]})
    return rows


def leave_one_out(d: pd.DataFrame, ind: str) -> dict:
    col = f"{ind}_init_logratio"
    d = d.dropna(subset=[col])
    est, ps = [], []
    for drop in d.index:
        x = d.drop(drop)
        fit = sm.Logit(x["init_won"], sm.add_constant(x[[col]] / np.log(2))).fit(disp=0)
        est.append(np.exp(fit.params[col])), ps.append(fit.pvalues[col])
    return {"model": f"{NAMES[ind]} alone", "sample": "any one war left out", "term": f"{NAMES[ind]}: odds ratio per doubling",
            "n_wars": len(d) - 1, "estimate": float(np.median(est)), "ci_low": min(est), "ci_high": max(est), "p": max(ps)}


def main() -> None:
    s = load()
    d = s[s["decided"]]
    both = d.dropna(subset=["gdp_init_logratio", "milex_init_logratio"])

    rows = [stronger(d, i, "all decided wars with data") for i in NAMES]
    rows += [stronger(both, i, "wars with both GDP and military spending") for i in ("gdp", "milex")]
    st = pd.DataFrame(rows)
    st.to_csv(ART / "core_stronger_side.csv", index=False)
    print(st.round(3).to_string(index=False))

    rows = []
    for i in NAMES:
        rows += logit(d, [i], f"{NAMES[i]} alone", "all decided wars with data")
    for i in ("gdp", "milex"):
        rows += logit(both, [i], f"{NAMES[i]} alone", "wars with both GDP and military spending")
    rows += logit(both, ["gdp", "milex"], "GDP and military spending together", "wars with both GDP and military spending")
    # The same joint model written as size and effort: spending = GDP x (spending / GDP).
    NAMES["milex_burden"] = "military spending as a share of GDP"
    rows += logit(both, ["gdp", "milex_burden"], "GDP and share of GDP spent on the military",
                  "wars with both GDP and military spending")
    m = pd.DataFrame(rows)
    m.to_csv(ART / "core_models.csv", index=False)
    print(m.round(3).to_string(index=False))

    rows = []
    for i in ("gdp", "milex"):
        label = f"{NAMES[i]} alone"
        if i == "gdp":
            rows += logit(d[~d["gdp_interpolated"]], [i], label, "GDP observed, not interpolated")
        rows += logit(d[d["n_states"] == 2], [i], label, "two-state wars only")
        rows += logit(d[~d["war_name"].isin(WORLD_WARS)], [i], label, "without the world wars")
        rows += logit(s, [i], label, "undecided wars counted as initiator not winning")
        for _, _, era in ERAS:
            rows += logit(d[d["era"] == era], [i], label, era)
        rows.append(leave_one_out(d, i))
    # other ways of measuring military spending
    NAMES.update(VARIANTS)
    for i in VARIANTS:
        st_row = stronger(d, i, "all decided wars with data")
        rows += [r | {"stronger_side_won": st_row["share"]} for r in logit(d, [i], f"{NAMES[i]} alone", "all decided wars with data")]
        rows += logit(d[d["days"] < 365], [i], f"{NAMES[i]} alone", "wars under a year")
        rows += logit(d[d["days"] >= 365], [i], f"{NAMES[i]} alone", "wars of a year or more")
    r = pd.DataFrame(rows)
    r.to_csv(ART / "core_robustness.csv", index=False)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
