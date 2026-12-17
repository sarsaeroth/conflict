"""Drafting step 25: figures for the Russian notebook, drawn from artifacts/ and data/processed/. One plot per file."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
F = importlib.import_module("08_figures")
plt, ART, BLUE, ORANGE, SOFT, GRID, INK = F.plt, F.ART, F.BLUE, F.ORANGE, F.SOFT, F.GRID, F.INK
AQUA = "#1baf7a"
PROC = ART.parent / "data" / "processed"


def quarters(ax, q) -> None:
    at = [i for i, v in enumerate(q) if v.endswith("Q1")]
    ax.set_xticks(at, [q[i][:4] for i in at])
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)


def kinds() -> None:
    t = pd.read_csv(ART / "russia_deaths_by_kind.csv")
    t = t[t.quarter.le("2026Q3")]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    late = list(t.quarter).index("2026Q1")
    ax.axvspan(late - .5, len(t) - .5, color=GRID, alpha=.5, lw=0)
    ax.text(late - .4, 17600, "still being\ncounted", fontsize=8.5, color=SOFT, va="top")
    for k, c, at, label in (("prisoners", AQUA, 4, "prisoners"), ("mobilised", ORANGE, 8, "mobilised"), ("volunteers", BLUE, 11, "volunteers")):
        ax.plot(range(len(t)), t[k], color=c, lw=2)
        ax.text(at - (.25 if k == "volunteers" else 0), t[k].iloc[at] + 450, label, ha="right" if k == "volunteers" else "center", fontsize=9.5, color=INK)
    quarters(ax, list(t.quarter))
    ax.set_ylim(0, 18000)
    ax.set_yticks(range(0, 18001, 3000), [f"{v:,}" for v in range(0, 18001, 3000)])
    ax.set_ylabel("documented deaths per quarter")
    ax.set_title("From called-up men and prisoners to paid volunteers")
    F.save(fig, "fig_russia_kinds.png")


def poverty() -> None:
    r = pd.read_csv(ART / "russia_rates.csv").merge(pd.read_csv(PROC / "russia_regions.csv")[["code", "poor", "men"]], on="code")
    cap = r.code.isin(["MOW", "SPE"])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for m, c in ((~cap, BLUE), (cap, ORANGE)):
        ax.scatter(r.poor[m], r.rate[m], s=r.men[m] / 12000 + 14, color=c, edgecolor="white", lw=1, alpha=.85)
    for code, name, dx, dy in (("MOW", "Moscow", .8, 60), ("SPE", "St Petersburg", .5, -95), ("TY", "Tyva", -.5, 60), ("ZAB", "Zabaykalsky", .6, 30), ("IN", "Ingushetia", -.3, 90), ("CE", "Chechnya", .4, 70), ("BU", "Buryatia", .6, 30)):
        s = r[r.code.eq(code)]
        if len(s):
            ax.annotate(name, (s.poor.iloc[0] + dx, s.rate.iloc[0] + dy), fontsize=9, color=INK, ha="right" if dx < 0 else "left")
    ax.set_xlim(0, 36)
    ax.set_ylim(0, 2600)
    ax.set_yticks(range(0, 2501, 500), [f"{v:,}" for v in range(0, 2501, 500)])
    ax.grid(color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("people below the poverty line in 2020, per cent")
    ax.set_ylabel("documented deaths per 100,000 men aged 16 to 61")
    ax.set_title("Deaths and poverty in 83 regions, the two capitals in orange (dot size: men)")
    F.save(fig, "fig_russia_poverty.png")


def payments() -> None:
    t = pd.read_csv(ART / "russia_bonus_by_month.csv")
    x = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.fill_between(x, t["min"] / 1e6, t["max"] / 1e6, color=BLUE, alpha=.15, lw=0)
    ax.plot(x, t["mean"] / 1e6, color=BLUE, lw=2)
    i = list(t.month).index("2025-06")
    ax.text(i, t["mean"].iloc[i] / 1e6 + .22, "average region", ha="center", fontsize=9.5, color=INK)
    ax.text(i, 3.15, "highest and lowest region", ha="center", fontsize=9.5, color=SOFT)
    at = [i for i, m in enumerate(t.month) if m.endswith("-01")]
    ax.set_xticks(at, [t.month[i][:4] for i in at])
    ax.set_ylim(0, 4.5)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.set_ylabel("million roubles, once, from the region")
    ax.set_title("What Russian regions pay for signing, on top of the federal bonus")
    F.save(fig, "fig_russia_payments.png")


def bonuses() -> None:
    t = pd.read_csv(ART / "russia_bonus_tests.csv")
    pick = [("B2 own payment", "months 2-7 before", "volunteers' deaths, main test"), ("placebo: mobilised and prisoners", "months 2-7 before", "called-up men and prisoners (no bonus)"),
            ("window 1-3", "own payment", "1 to 3 months later"), ("window 4-12 (from October 2023)", "own payment", "4 to 12 months later"), ("to June 2025", "own payment", "only to June 2025"),
            ("without Moscow and St Petersburg", "own payment", "without the two capitals"), ("B3 with neighbours", "best within 1,000 km", "best payment within 1,000 km")]
    rows = []
    for test, term, label in pick:
        r = t[t.test.eq(test) & t.term.eq(term)].iloc[0]
        rows.append((label, r.elasticity, r.low, r.high))
    s = pd.read_csv(ART / "russia_signings_tests.csv").set_index("test").loc["B MAIN: within region, all three periods"]
    rows.append(("signings from published charts", s.elasticity, s.low, s.high))
    F.forest(rows, "fig_russia_bonus_effect.png", "Per cent more deaths or signings for one per cent more pay", "elasticity with 95% interval", [-.75, -.5, -.25, 0, .25, .5, .75], False, gaps=(1, 2, 6, 7))


def ages() -> None:
    t = pd.read_csv(ART / "russia_age_by_quarter.csv")
    t = t[t.group.eq("volunteers") & t.quarter.between("2023Q1", "2026Q2")].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, c, label in (("share_25_49", BLUE, "25 to 49"), ("share_50_up", ORANGE, "50 and over"), ("share_under_25", AQUA, "under 25")):
        ax.plot(t.index, t[k], color=c, lw=2)
        ax.text(len(t) - .8, t[k].iloc[-1], label, va="center", fontsize=9.5, color=INK)
    quarters(ax, list(t.quarter))
    ax.set_ylim(0, 1)
    ax.set_xlim(-.3, len(t) + 1.3)
    ax.set_ylabel("share of volunteers killed")
    ax.set_title("The middle ages shrank and both ends grew; the average did not move")
    F.save(fig, "fig_russia_ages.png")


def abroad() -> None:
    t = pd.read_csv(ART / "russia_home_and_abroad.csv")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(range(len(t)), t.foreigners_identified, width=.6, color=BLUE)
    for i, r in t.iterrows():
        ax.text(i, r.foreigners_identified + 250, f"{int(r.foreigners_identified):,}", ha="center", fontsize=9.5, color=INK)
    ax.set_xticks(range(len(t)), [f"{int(r.year)}" + ("\n(nine months)" if r.year == 2026 else "") for r in t.itertuples()])
    ax.set_ylim(0, 18000)
    ax.set_yticks(range(0, 18001, 3000), [f"{v:,}" for v in range(0, 18001, 3000)])
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.set_ylabel("foreigners identified, by year of contract")
    ax.set_title("Foreigners who signed with the Russian army, as counted by Ukraine in October 2026")
    F.save(fig, "fig_foreign_by_year.png")


def income() -> None:
    t = pd.read_csv(ART / "origins_by_income.csv").set_index("third")
    cols, ramp = ["none", "1-99", "100-499", "500-999", "1000+"], ["#e1e0d9", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
    fig, ax = plt.subplots(figsize=(8, 3.1))
    for y, (name, r) in enumerate(t.iterrows()):
        left, n = 0, r[cols].sum()
        for c, col in zip(cols, ramp):
            w = r[c] / n
            ax.barh(y, w, left=left, color=col, height=.6, edgecolor="white", lw=1.5, label=c if y == 0 else None)
            if r[c] > 1:
                ax.text(left + w / 2, y, int(r[c]), ha="center", va="center", fontsize=9, color="white" if c in cols[2:] else INK)
            left += w
    ax.set_yticks(range(3), [f"{n}\n(median ${int(v):,} a head)" for n, v in t.median_income.items()])
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of the 51 countries in each third; numbers are countries")
    ax.legend(title="recruits", ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.25))
    ax.set_title("Countries outside the former Soviet Union, by income")
    F.save(fig, "fig_origins_income.png")


if __name__ == "__main__":
    kinds(), poverty(), payments(), bonuses(), ages(), abroad(), income()
