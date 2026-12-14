"""P2 step 8: what war does to the economies of those who fight it.

For each war participant with annual GDP (Maddison, observed years only, not interpolated)
from six years before the war to five after: extend its growth over the five pre-war years
as a straight trend, and measure GDP k years after the war ended as a ratio to that trend.
1.0 means back on the pre-war path; 0.9 means 10% below it.

A trend extended this way drifts even without a war (growth slows as countries develop),
so the same calculation is run on every peacetime window of the same length for states
with no war within reach. That placebo is the baseline, not 1.0.

Groups: outcome, whether the state started the war, wars under and over a year, era, and
whether the war was fought in the state's own region (a rough stand-in for fighting at
home; COW records only the region).

Reads data/processed/gdp.csv, wars.csv.
Writes artifacts/economy_gap.csv, economy_gap_tests.csv, economy_trajectory.csv,
fig_gdp_after_war.png.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC, ART = ROOT / "data" / "processed", ROOT / "artifacts"
PRE, POST = 5, 10
BLUE, RED, GREY = "#2a6f97", "#bc4749", "#9a9a9a"
# COW region of a state from its country code, and the regions each WhereFought code covers
REGION = [(2, 199, 1), (200, 399, 2), (400, 599, 4), (600, 699, 6), (700, 899, 7), (900, 999, 9)]
FOUGHT = {1: {1}, 2: {2}, 4: {4}, 6: {6}, 7: {7}, 9: {9}, 11: {2, 6}, 12: {2, 7}, 13: {1, 7}, 14: {2, 4, 6},
          15: {2, 4, 6, 7}, 16: {4, 6, 7, 9}, 17: {7, 9}, 18: {4, 6}, 19: {2, 4, 6, 7, 9}}


def region(ccode: int) -> int:
    return next(r for lo, hi, r in REGION if lo <= ccode <= hi)


def gaps(lg: pd.Series, ccode: int, start: int, end: int) -> dict | None:
    """Ratio of GDP to the extended pre-war trend, k years after `end`, for k = 0..POST."""
    years = range(start - PRE - 1, end + 6)
    if any((ccode, y) not in lg.index for y in years):
        return None
    base, growth = lg[(ccode, start - 1)], (lg[(ccode, start - 1)] - lg[(ccode, start - PRE - 1)]) / PRE
    out = {}
    for k in range(POST + 1):
        y = end + k
        out[k] = np.exp(lg[(ccode, y)] - (base + growth * (y - (start - 1)))) if (ccode, y) in lg.index else np.nan
    return out


def main() -> None:
    g = pd.read_csv(PROC / "gdp.csv")
    g = g[~g["gdp_interpolated"]]
    lg = np.log(g.set_index(["ccode", "year"])["gdp"])
    wars = pd.read_csv(PROC / "wars.csv")
    wars = wars[~wars["ongoing"]]
    wars = wars.sort_values(["war_num", "ccode", "start_year"]).drop_duplicates(["war_num", "ccode"])
    war_days = wars.groupby("war_num")["days_at_war"].max()

    rows = []
    for r in wars.itertuples():
        gp = gaps(lg, r.ccode, int(r.start_year), int(r.end_year))
        if gp is None:
            continue
        rows.append({"war_num": r.war_num, "war_name": r.war_name, "ccode": r.ccode, "state": r.state,
                     "start_year": r.start_year, "end_year": r.end_year, "outcome": r.outcome,
                     "role": "initiator" if r.initiator else "other participant",
                     "length": "a year or more" if war_days[r.war_num] >= 365 else "under a year",
                     "era": "1816-1913" if r.start_year <= 1913 else "1914-1945" if r.start_year <= 1945 else "1946-2020",
                     "where": "own region" if region(r.ccode) in FOUGHT.get(r.where_fought, set()) else "elsewhere",
                     **{f"k{k}": v for k, v in gp.items()}})
    e = pd.DataFrame(rows)

    # placebo: every one-year window for a state with no war from six years before to ten after
    at_war = {(r.ccode, y) for r in wars.itertuples() for y in range(int(r.start_year), int(r.end_year) + 1)}
    prow = []
    for ccode, years in g.groupby("ccode")["year"]:
        for y in years:
            if any((ccode, t) in at_war for t in range(y - PRE - 1, y + POST + 1)):
                continue
            gp = gaps(lg, ccode, y, y)
            if gp is not None:
                prow.append({"ccode": ccode, "start_year": y, **{f"k{k}": v for k, v in gp.items()}})
    p = pd.DataFrame(prow)
    # windows from the same state overlap, so the placebo is summarised per state first
    p_state = p.groupby("ccode")[[f"k{k}" for k in range(POST + 1)]].median()

    rows, tests = [], []
    groups = [("all participants", e)] + [(f"{col}: {v}", x) for col in ("outcome", "role", "length", "era", "where")
                                          for v, x in e.groupby(col)]
    for label, x in groups:
        row = {"group": label, "n": len(x)}
        for k in (0, 1, 5, 10):
            row[f"median_ratio_to_trend_{k}y_after"] = x[f"k{k}"].median()
        row["share_below_trend_5y_after"] = (x["k5"] < 1).mean()
        row["share_over_20pct_below_trend_5y_after"] = (x["k5"] < 0.8).mean()
        rows.append(row)
        tests.append({"group": label, "n": len(x), "median_5y_after": x["k5"].median(),
                      "placebo_median_5y_after": p_state["k5"].median(),
                      "p_vs_placebo": stats.mannwhitneyu(x["k5"].dropna(), p_state["k5"].dropna()).pvalue})
    rows.append({"group": "placebo: peacetime windows, per state", "n": len(p_state),
                 **{f"median_ratio_to_trend_{k}y_after": p_state[f"k{k}"].median() for k in (0, 1, 5, 10)},
                 "share_below_trend_5y_after": (p_state["k5"] < 1).mean(),
                 "share_over_20pct_below_trend_5y_after": (p["k5"] < 0.8).mean()})
    for col, a, b in (("outcome", "win", "lose"), ("role", "initiator", "other participant"),
                      ("length", "under a year", "a year or more"), ("where", "own region", "elsewhere")):
        xa, xb = e[e[col] == a]["k5"].dropna(), e[e[col] == b]["k5"].dropna()
        tests.append({"group": f"{a} against {b}", "n": len(xa) + len(xb), "median_5y_after": xa.median(),
                      "placebo_median_5y_after": xb.median(), "p_vs_placebo": stats.mannwhitneyu(xa, xb).pvalue})
    gap, tst = pd.DataFrame(rows), pd.DataFrame(tests).rename(columns={"placebo_median_5y_after": "comparison_median_5y_after",
                                                                         "p_vs_placebo": "p"})
    gap.to_csv(ART / "economy_gap.csv", index=False)
    tst.to_csv(ART / "economy_gap_tests.csv", index=False)
    print(f"participations with annual GDP: {len(e)} of {len(wars)}, in {e['war_num'].nunique()} wars")
    print(gap.round(3).to_string(index=False))
    print(tst.round(3).to_string(index=False))

    ks = [f"k{k}" for k in range(POST + 1)]
    traj = pd.DataFrame({"winners": e[e["outcome"] == "win"][ks].median(), "losers": e[e["outcome"] == "lose"][ks].median(),
                         "no decision": e[e["outcome"] == "other"][ks].median(), "peacetime placebo": p_state[ks].median()})
    traj.index = range(POST + 1)
    traj.index.name = "years_after_war_end"
    traj.to_csv(ART / "economy_trajectory.csv")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for col, color, style in (("winners", BLUE, "-"), ("losers", RED, "-"), ("no decision", "#6a994e", "-"), ("peacetime placebo", GREY, "--")):
        ax.plot(traj.index, traj[col], color=color, ls=style, marker="o", ms=4, label=col.capitalize())
    ax.axhline(1, color="k", lw=0.8)
    ax.set_ylim(0, 1.5), ax.set_xlabel("Years after the war ended"), ax.set_ylabel("Median GDP as a ratio to the pre-war trend")
    ax.set_title("GDP after a war, against the path it was on before")
    ax.legend(frameon=False, ncol=2)
    fig.savefig(ART / "fig_gdp_after_war.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
