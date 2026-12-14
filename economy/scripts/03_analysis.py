"""P2 step 3: tests and figures.

Q1  Does the materially stronger side win interstate wars, and do economic
    indicators (energy, iron/steel, GDP) predict the winner better than military
    ones (spending, personnel)?
Q2  How far do participants mobilize, and what does war do to winners' and
    losers' output afterwards?
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
ART = ROOT / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
sns.set_theme(context="notebook", style="whitegrid")

LABELS = {
    "cinc": "CINC composite", "milex": "Military spending", "milper": "Military personnel",
    "irst": "Iron & steel output", "pec": "Energy consumption", "tpop": "Population", "gdp": "GDP",
}
KIND = {"cinc": "composite", "milex": "military", "milper": "military",
        "irst": "economic", "pec": "economic", "tpop": "demographic", "gdp": "economic"}


def symmetric_logit(y: pd.Series, X: pd.DataFrame):
    """Logit with no intercept: P(side 1 wins) = logistic(X @ beta).

    COW lists the eventual winner as side 1 in most wars, so "side 1" is not a
    neutral label and an intercept would absorb the outcome. Without one the
    model is invariant to swapping the two sides, which is what we want: equal
    capabilities imply even odds.
    """
    return sm.Logit(y, X).fit(disp=0)


def q1(sides: pd.DataFrame) -> pd.DataFrame:
    d = sides[sides["winner_side"] > 0].copy()
    d["side1_won"] = (d["winner_side"] == 1).astype(int)
    rows = []
    for ind, label in LABELS.items():
        a, b = d[f"{ind}_side1"], d[f"{ind}_side2"]
        ok = a.notna() & b.notna() & (a != b)
        stronger_won = ((a > b) == (d["side1_won"] == 1))[ok]
        n, k = int(ok.sum()), int(stronger_won.sum())
        row = {"indicator": label, "kind": KIND[ind], "n_wars": n, "stronger_won": k,
               "share": k / n, "binom_p": stats.binomtest(k, n, 0.5).pvalue}
        lo, hi = stats.binomtest(k, n, 0.5).proportion_ci(method="wilson")
        row["ci_lo"], row["ci_hi"] = lo, hi
        lr = d[["side1_won", f"{ind}_logratio"]].dropna()
        fit = symmetric_logit(lr["side1_won"], lr[[f"{ind}_logratio"]])
        b = fit.params.iloc[0]
        # p_2x: implied win probability for a side with twice the opponent's capability
        row.update(logit_n=len(lr), logit_coef=b, logit_p=fit.pvalues.iloc[0],
                   p_win_at_2x=1 / (1 + np.exp(-b * np.log(2))))
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(ART / "stronger_side_wins.csv", index=False)

    init = d[d["initiator_side"] > 0]
    k, n = int((init["initiator_side"] == init["winner_side"]).sum()), len(init)
    print(f"\ninitiator won {k}/{n} = {k / n:.3f}  (binomial p={stats.binomtest(k, n, 0.5).pvalue:.4f})")

    # Same wars for every indicator, so differences are not a sample artifact.
    common = ["milper", "pec", "tpop", "cinc"]
    c = d.dropna(subset=[f"{i}_logratio" for i in common])
    print(f"\ncommon sample ({len(c)} wars) -- share won by stronger side:")
    for ind in common:
        s = ((c[f"{ind}_logratio"] > 0) == (c["side1_won"] == 1)).mean()
        print(f"  {LABELS[ind]:22s} {s:.3f}")
    fit = symmetric_logit(c["side1_won"], c[["milper_logratio", "pec_logratio"]])
    with open(ART / "logit_military_vs_economic.txt", "w") as fh:
        fh.write(fit.summary().as_text().split("Date:")[0] + "\n")
        fh.write(fit.summary().tables[1].as_text() + "\n")
    print(fit.summary().tables[1])

    # By era: does the economic edge matter more in the industrial age?
    d["era"] = pd.cut(d["start_year"], [1815, 1913, 1945, 2026], labels=["1816-1913", "1914-1945", "1946-2020"])
    era = []
    for e, g in d.groupby("era", observed=True):
        for ind in ["cinc", "milper", "pec"]:
            a, b = g[f"{ind}_side1"], g[f"{ind}_side2"]
            ok = a.notna() & b.notna() & (a != b)
            k = int(((a > b) == (g["side1_won"] == 1))[ok].sum())
            era.append({"era": e, "indicator": LABELS[ind], "n_wars": int(ok.sum()), "share": k / ok.sum()})
    pd.DataFrame(era).to_csv(ART / "stronger_side_wins_by_era.csv", index=False)
    print("\n", pd.DataFrame(era).pivot(index="era", columns="indicator", values="share").round(3))

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    t = tab.sort_values("share")
    colors = t["kind"].map({"economic": "#2a6f97", "military": "#bc4749", "demographic": "#7f7f7f", "composite": "#444444"})
    ax.barh(t["indicator"] + " (n=" + t["n_wars"].astype(str) + ")", t["share"], color=colors,
            xerr=[t["share"] - t["ci_lo"], t["ci_hi"] - t["share"]], ecolor="#222", capsize=3)
    ax.axvline(0.5, color="k", ls="--", lw=1)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of decided wars won by the side stronger on this indicator")
    ax.set_title("Interstate wars 1823-2020: does the stronger side win?")
    fig.savefig(ART / "fig_stronger_side_wins.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return tab


def q2(panel: pd.DataFrame) -> None:
    # Mobilization: peak index during the war, relative to the pre-war year.
    war = panel[panel["at_war"]]
    peak = war.groupby(["war_num", "ccode", "outcome"])[["milper_idx", "milex_idx", "milex_real_idx", "pec_idx", "irst_idx"]].max().reset_index()
    mob = peak[["milper_idx", "milex_idx", "milex_real_idx", "pec_idx", "irst_idx"]].describe(percentiles=[.25, .5, .75]).T
    mob.to_csv(ART / "mobilization_peak.csv")
    print("\npeak wartime level relative to pre-war year (1.0 = unchanged):")
    print(mob[["count", "25%", "50%", "75%"]].round(2).to_string())
    wl = peak[peak["outcome"].isin(["win", "lose"])]
    u = stats.mannwhitneyu(wl.loc[wl.outcome == "win", "milper_idx"].dropna(),
                           wl.loc[wl.outcome == "lose", "milper_idx"].dropna())
    print("median peak personnel index  win: %.2f  lose: %.2f  (Mann-Whitney p=%.3f)" % (
        wl.loc[wl.outcome == "win", "milper_idx"].median(), wl.loc[wl.outcome == "lose", "milper_idx"].median(), u.pvalue))

    traj = panel.groupby("rel_year")[["milper_idx", "pec_idx"]].median()
    traj["n"] = panel.groupby("rel_year")["milper_idx"].count()
    traj.to_csv(ART / "mobilization_trajectory.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(traj.index, traj["milper_idx"], marker="o", color="#bc4749", label="Military personnel")
    ax.plot(traj.index, traj["pec_idx"], marker="s", color="#2a6f97", label="Energy consumption")
    ax.axvline(0, color="k", ls="--", lw=1)
    ax.axhline(1, color="grey", lw=1)
    ax.set_ylim(0, 2.5)
    ax.set_xlabel("Years since war start")
    ax.set_ylabel("Median level (pre-war year = 1)")
    ax.set_title("War participants: mobilization and energy use around war onset")
    ax.legend()
    fig.savefig(ART / "fig_mobilization.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Output after the war: winners vs losers, real GDP relative to pre-war.
    g = panel[panel["outcome"].isin(["win", "lose"])].dropna(subset=["gdp_idx"])
    gt = g.groupby(["rel_year", "outcome"])["gdp_idx"].agg(["median", "count"]).unstack()
    gt.to_csv(ART / "gdp_trajectory_win_lose.csv")
    print("\nreal GDP relative to pre-war year, winners vs losers:")
    out = []
    for k in (1, 3, 5, 10):
        w = g[(g.rel_year == k) & (g.outcome == "win")]["gdp_idx"]
        l = g[(g.rel_year == k) & (g.outcome == "lose")]["gdp_idx"]
        p = stats.mannwhitneyu(w, l).pvalue
        out.append({"rel_year": k, "win_median": w.median(), "n_win": len(w), "lose_median": l.median(), "n_lose": len(l), "mw_p": p})
    out = pd.DataFrame(out)
    out.to_csv(ART / "gdp_win_lose_tests.csv", index=False)
    print(out.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for oc, col in (("win", "#2a6f97"), ("lose", "#bc4749")):
        ax.plot(gt.index, gt[("median", oc)], marker="o", color=col, label={"win": "Winners", "lose": "Losers"}[oc])
    ax.axvline(0, color="k", ls="--", lw=1)
    ax.axhline(1, color="grey", lw=1)
    ax.set_ylim(0, 2.0)
    ax.set_xlabel("Years since war start")
    ax.set_ylabel("Median real GDP (pre-war year = 1)")
    ax.set_title("Real GDP around war onset: winners vs losers")
    ax.legend()
    fig.savefig(ART / "fig_gdp_win_lose.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    sides = pd.read_csv(PROC / "war_sides.csv")
    sides = sides[~sides["ongoing"]]
    panel = pd.read_csv(PROC / "war_panel.csv")
    tab = q1(sides)
    print("\n", tab.round(3).to_string(index=False))
    q2(panel)


if __name__ == "__main__":
    main()
