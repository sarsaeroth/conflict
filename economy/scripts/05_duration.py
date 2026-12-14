"""P2 step 5: how long wars last, and whether that changes what wins them.

Most interstate wars are short. If a war is decided by the forces that exist on the first
day, an economy has no time to matter; if it drags on, the larger economy can out-produce
the other side. So:

1. How long do wars last, by era?
2. How does the initiator fare in short and long wars?
3. Do the GDP, military-spending and personnel ratios predict the winner differently in
   wars under and over a year?
4. Are evenly matched wars longer? (Rank correlation of duration with how lopsided the
   two sides were.)

Reads data/processed/war_sides.csv.
Writes artifacts/duration_distribution.csv, duration_outcomes.csv, duration_models.csv,
duration_parity.csv, fig_duration.png, fig_initiator_by_duration.png.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
core = importlib.import_module("04_core")

ART = core.ART
BINS = [(0, 30, "under 30 days"), (30, 180, "1-6 months"), (180, 365, "6-12 months"),
        (365, 730, "1-2 years"), (730, 10**6, "over 2 years")]
BLUE, RED, GREY = "#2a6f97", "#bc4749", "#9a9a9a"


def main() -> None:
    s = core.load()
    s["bin"] = ""
    for lo, hi, name in BINS:
        s.loc[(s["days"] >= lo) & (s["days"] < hi), "bin"] = name
    s["long"] = s["days"] >= 365
    order = [b[2] for b in BINS]

    # 1. distribution
    rows = [{"wars": "all", "n": len(s), "median_days": s["days"].median(), "under_30_days": (s["days"] < 30).mean(),
             "under_6_months": (s["days"] < 180).mean(), "under_1_year": (s["days"] < 365).mean()}]
    for era, g in s.groupby("era"):
        rows.append({"wars": era, "n": len(g), "median_days": g["days"].median(), "under_30_days": (g["days"] < 30).mean(),
                     "under_6_months": (g["days"] < 180).mean(), "under_1_year": (g["days"] < 365).mean()})
    dist = pd.DataFrame(rows)
    dist.to_csv(ART / "duration_distribution.csv", index=False)
    print(dist.round(3).to_string(index=False))

    # 2. outcomes by duration
    out = s.groupby("bin")["result"].value_counts().unstack(fill_value=0).reindex(order)
    out = out[["initiator wins", "target wins", "no decision"]]
    out["n"] = out.sum(axis=1)
    out["initiator_win_share"] = out["initiator wins"] / out["n"]
    t = pd.crosstab(s["long"], s["result"] == "initiator wins")
    out.loc["under a year vs longer: Fisher p", "initiator_win_share"] = stats.fisher_exact(t.to_numpy()).pvalue
    rho = stats.spearmanr(s["days"], s["result"] == "initiator wins")
    out.loc["rank correlation of days with initiator winning", "initiator_win_share"] = rho.statistic
    out.loc["rank correlation p", "initiator_win_share"] = rho.pvalue
    out.to_csv(ART / "duration_outcomes.csv")
    print(out.round(3).to_string())

    # 3. what predicts the winner in short and long wars
    d = s[s["decided"]]
    rows = []
    for ind in ("gdp", "milex", "milper", "pec"):
        for label, g in (("under a year", d[~d["long"]]), ("a year or more", d[d["long"]])):
            st = core.stronger(g, ind, label)
            lg = [r for r in core.logit(g, [ind], "", label) if "odds ratio" in r.get("term", "")][0]
            rows.append({"indicator": core.NAMES[ind], "wars": label, "n_wars": st["n_wars"],
                         "stronger_side_won": st["share"], "binomial_p": st["p"],
                         "odds_ratio_per_doubling": lg["estimate"], "ci_low": lg["ci_low"], "ci_high": lg["ci_high"],
                         "logit_p": lg["p"]})
        col = f"{ind}_init_logratio"
        x = d.dropna(subset=[col]).copy()
        x["ratio"], x["ratio_x_long"], x["is_long"] = x[col] / np.log(2), x[col] / np.log(2) * x["long"], x["long"].astype(float)
        fit = sm.Logit(x["init_won"], sm.add_constant(x[["ratio", "is_long", "ratio_x_long"]])).fit(disp=0)
        rows.append({"indicator": core.NAMES[ind], "wars": "difference, long against short", "n_wars": len(x),
                     "odds_ratio_per_doubling": np.exp(fit.params["ratio_x_long"]), "logit_p": fit.pvalues["ratio_x_long"]})
    m = pd.DataFrame(rows)
    m.to_csv(ART / "duration_models.csv", index=False)
    print(m.round(3).to_string(index=False))

    # 4. are evenly matched wars longer?
    rows = []
    for ind in ("cinc", "gdp", "milex", "milper"):
        x = s.dropna(subset=[f"{ind}_init_logratio"])
        r = stats.spearmanr(x[f"{ind}_init_logratio"].abs(), x["days"])
        rows.append({"indicator": core.NAMES[ind], "n_wars": len(x), "rank_correlation_lopsidedness_with_days": r.statistic, "p": r.pvalue})
    par = pd.DataFrame(rows)
    par.to_csv(ART / "duration_parity.csv", index=False)
    print(par.round(3).to_string(index=False))

    # figures: one plot each
    counts = s["bin"].value_counts().reindex(order)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(order, counts / len(s), color=BLUE)
    for i, v in enumerate(counts):
        ax.text(i, v / len(s) + 0.02, f"{v}", ha="center", fontsize=9)
    ax.set_ylim(0, 1), ax.set_ylabel("Share of wars")
    ax.set_title(f"Most interstate wars are over within a year (n={len(s)}, 1823-2003)")
    fig.savefig(ART / "fig_duration.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    share = out.loc[order, ["initiator wins", "target wins", "no decision"]].div(out.loc[order, "n"], axis=0)
    bottom = np.zeros(len(order))
    for col, color in zip(share.columns, (BLUE, RED, GREY)):
        ax.bar(order, share[col], bottom=bottom, color=color, label=col.capitalize())
        bottom += share[col].to_numpy()
    ax.set_ylim(0, 1), ax.set_ylabel("Share of wars"), ax.legend(frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    ax.set_title("The longer the war, the worse the initiator does")
    fig.savefig(ART / "fig_initiator_by_duration.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
