"""Trade step 10: figures for the notebook, and one small table.

One plot per file, dpi 150; shares on 0-1; changes in shares on a fixed scale of +/-0.05.
Writes artifacts/fig_*.png and xinjiang_by_third.csv (share supporting China by thirds of
Chinese finance and of prior UN voting lean).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART, PROC = ROOT / "artifacts", ROOT / "data" / "processed"
BLUE, RED, GREEN, GREY = "#4c72b0", "#c44e52", "#55a868", "#8c8c8c"


def save(fig, name: str) -> None:
    fig.savefig(ART / name, dpi=150, bbox_inches="tight"); plt.close(fig)


def grt_rounds() -> None:
    e = pd.read_csv(ART / "grt_effects.csv")
    e = e[e["variable"].str.startswith("gattPP_round")].reset_index(drop=True)
    labels = ["to 1948", "1949-50", "1951-55", "1956-60", "1961-66", "1967-78", "1979-93", "1994-2004"]       # the periods between rounds, as ROUNDS in step 01
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(e))
    ax.errorbar(x, e["rise_in_trade_pct"], yerr=[e["rise_in_trade_pct"] - e["ci_low_pct"], e["ci_high_pct"] - e["rise_in_trade_pct"]], fmt="o", color=BLUE, capsize=3)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(x, labels, fontsize=8); ax.set_ylim(-20, 180)
    ax.set_ylabel("trade between two participants, % above non-participants")
    ax.set_title("Goldstein, Rivers and Tomz (2007) replicated: the gain by period of the trade rounds")
    save(fig, "fig_grt_rounds.png")


def wto_joining() -> None:
    c = pd.read_csv(ART / "wto_joining_curve.csv")
    c = c[c["sample"] == "all joiners 1996-2020"].sort_values("years_from_joining")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.fill_between(c["years_from_joining"], c["ci_low"], c["ci_high"], color=BLUE, alpha=0.2)
    ax.plot(c["years_from_joining"], c["coef"], "o-", color=BLUE)
    ax.axhline(0, color=GREY, lw=0.8); ax.axvline(-0.5, color=GREY, lw=0.8, ls="--")
    ax.set_xticks(range(-9, 12, 2)); ax.set_ylim(-0.5, 0.5); ax.set_xlabel("years from the year both states were WTO members (end points group earlier and later years)")
    ax.set_ylabel("log imports, against the year before")
    ax.set_title("Trade within a pair before and after one side joins the WTO, 1996-2020")
    save(fig, "fig_wto_joining.png")


def africa_shares() -> None:
    p = pd.read_csv(PROC / "influence_panel.csv")
    a = p[(p["region"] == "Africa") & p["year"].between(2000, 2024)].groupby("year")[["trade_share_china", "trade_share_us", "trade_share_russia"]].mean()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for col, lab, c in (("trade_share_china", "China", RED), ("trade_share_us", "United States", BLUE), ("trade_share_russia", "Russia", GREEN)):
        ax.plot(a.index, a[col], color=c, label=lab)
    ax.set_ylim(0, 1); ax.set_ylabel("share of the country's goods trade (mean across African states)")
    ax.set_title("Whose trade it is: African states, 2000-2024"); ax.legend(frameon=False)
    save(fig, "fig_africa_trade_shares.png")


def bri(outcome: str, title: str, name: str, lim: float, ylabel: str) -> None:
    e = pd.read_csv(ART / "bri_event_study.csv")
    e = e[(e["outcome"] == outcome) & (e["sample"] == "all countries")].sort_values("years_from_joining")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.fill_between(e["years_from_joining"], e["ci_low"], e["ci_high"], color=RED, alpha=0.2)
    ax.plot(e["years_from_joining"], e["coef"], "o-", color=RED)
    ax.axhline(0, color=GREY, lw=0.8); ax.axvline(-0.5, color=GREY, lw=0.8, ls="--")
    ax.set_ylim(-lim, lim); ax.set_xlabel("years from joining the Belt and Road (end points group earlier and later years)")
    ax.set_ylabel(ylabel); ax.set_title(title)
    save(fig, name)


def huawei_groups() -> None:
    g = pd.read_csv(ART / "huawei_timing_groups.csv")
    names = {(1, 0): "US tie, low China trade", (1, 1): "US tie, high China trade", (0, 0): "no tie, low China trade", (0, 1): "no tie, high China trade"}
    cols = ["restricted_by_end_2019", "restricted_by_end_2021", "restricted_by_end_2023", "restricted_by_end_2026"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (tie, hi), lab in names.items():
        r = g[(g["us_tie"] == tie) & (g["china_trade_high"] == hi)].iloc[0]
        ax.plot([2019, 2021, 2023, 2026], [r[c] for c in cols], marker="o", color=BLUE if tie else RED, ls="-" if not hi else "--", label=f"{lab} (n={int(r['states'])})")
    ax.set_ylim(0, 1); ax.set_xticks([2019, 2021, 2023, 2026]); ax.set_ylabel("share of states with a restriction on Huawei or ZTE")
    ax.set_xlabel("by the end of"); ax.set_title("Who has restricted Huawei, by US security tie and trade with China")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig_huawei_groups.png")


def xinjiang() -> None:
    d = pd.read_csv(ART / "xinjiang_data.csv")
    rows = []
    for col, lab in (("china_finance_stock", "Chinese finance 2000-17, share of GDP"), ("lean_china", "UN voting lean toward China, 2017")):
        f = d.dropna(subset=[col]).copy()
        f["third"] = pd.qcut(f[col].rank(method="first"), 3, labels=["lowest third", "middle third", "highest third"])
        for t, g in f.groupby("third", observed=True):
            rows.append({"split_by": lab, "third": t, "states": len(g), "supported_china": g["ever_support"].mean(), "criticised_china": g["ever_condemn"].mean()})
    t = pd.DataFrame(rows)
    t.to_csv(ART / "xinjiang_by_third.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(3); w = 0.38
    for i, (lab, g) in enumerate(t.groupby("split_by", sort=False)):
        b = ax.bar(x + (i - 0.5) * w, g["supported_china"], w, label=lab, color=(RED, BLUE)[i])
        ax.bar_label(b, labels=[f"{v:.0%}" for v in g["supported_china"]], fontsize=8, padding=2)
    ax.set_xticks(x, ["lowest third", "middle third", "highest third"]); ax.set_ylim(0, 1)
    ax.set_ylabel("share signing a statement supporting China"); ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Who signed for China on Xinjiang, 2019-2020")
    save(fig, "fig_xinjiang_thirds.png")


def main() -> None:
    grt_rounds(); wto_joining(); africa_shares()
    bri("import_share_china", "China's share of a country's imports around joining the Belt and Road", "fig_bri_imports.png", 0.05, "share of imports, against the year before joining")
    bri("lean_china", "UN voting lean toward China around joining the Belt and Road", "fig_bri_lean.png", 0.5, "voting lean (ideal-point units), against the year before joining")
    huawei_groups(); xinjiang()
    print("wrote 7 figures and xinjiang_by_third.csv")


if __name__ == "__main__":
    main()
