"""Drafting step 08: figures for the notebook, drawn from artifacts/ only. One plot per file; one scale per kind of quantity."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ART = Path(__file__).resolve().parents[1] / "artifacts"
BLUE, ORANGE, INK, SOFT, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK, "axes.titlecolor": INK,
                     "axes.titlesize": 11, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name: str) -> None:
    fig.savefig(ART / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def rates() -> None:
    t = pd.read_csv(ART / "recruit_rates.csv")
    names = list(dict.fromkeys(t.regime))
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for k, (war, colour, label) in enumerate(((0, BLUE, "at peace"), (1, ORANGE, "at war that year or the year before"))):
        s = t[t.war.eq(war)].set_index("regime").loc[names]
        x = np.arange(len(names)) + (k - .5) * .34
        ax.bar(x, s.fighters_per_1000, width=.32, color=colour, label=label)
        for a, v, n, c in zip(x, s.fighters_per_1000, s.fighters, s.country_years):
            ax.text(a, v + .4, f"{int(n)} in\n{int(c):,}", ha="center", va="bottom", fontsize=8.5, color=SOFT)
    ax.set_xticks(range(len(names)), ["closed\n(under 0.25)", "middle\n(0.25 to 0.5)", "democratic\n(over 0.5)"])
    ax.set_ylim(0, 25)
    ax.set_ylabel("new policies per 1,000 country-years")
    ax.set_xlabel("V-Dem electoral democracy score")
    ax.set_title("New policies to recruit foreigners to fight, 1946-2015")
    ax.legend(frameon=False)
    save(fig, "fig_recruit_rates.png")


def forest(rows: list[tuple[str, float, float, float]], name: str, title: str, xlabel: str, ticks: list[float], odds: bool, gaps: tuple[int, ...] = ()) -> None:
    """Estimate and 95% interval per row, top to bottom; `gaps` are rows that start a new group."""
    y, at = 0.0, []
    for i in range(len(rows)):
        y += 1.6 if i in gaps else 1
        at.append(y)
    fig, ax = plt.subplots(figsize=(8, .36 * y + 1.2))
    for pos, (_, b, lo, hi) in zip(at, rows):
        clear = (lo > (1 if odds else 0)) or (hi < (1 if odds else 0))
        ax.plot([lo, hi], [pos, pos], color=BLUE, lw=2)
        ax.plot(b, pos, "o", ms=8, mec=BLUE, mew=2, mfc=BLUE if clear else "white")
    ax.axvline(1 if odds else 0, color=SOFT, lw=1)
    if odds:
        ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(ticks[0], ticks[-1])
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.set_yticks(at, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title, x=0)
    save(fig, name)


def odds_row(label: str, r: pd.Series) -> tuple[str, float, float, float]:
    """Odds ratio per standard deviation, or yes against no, with a 95% interval from the clustered error."""
    sd = np.log(r.odds_ratio_per_sd_or_yes) / r.b
    return label, *(float(np.exp(sd * (r.b + z * r.se))) for z in (0, -1.96, 1.96))


def drivers() -> None:
    t = pd.read_csv(ART / "recruit_tests.csv")
    t = t[t.outcome.eq("fighters")].set_index("claim")
    show = {"being at war": "at war (yes)", "democracy": "democracy (+1 SD)", "personal rule, among dictatorships": "personal rule, dictatorships only (+1 SD)",
            "coup attempt in the last five years": "coup attempt, last 5 years (yes)", "high income": "income per head (+1 SD)", "small population": "population (+1 SD)"}
    forest([odds_row(v, t.loc[k]) for k, v in show.items()], "fig_recruit_drivers.png", "What goes with starting to recruit foreigners to fight",
           "odds ratio, 95% interval (log scale; filled: interval excludes 1)", [.1, .25, .5, 1, 2, 4, 10, 40], True)
    c = pd.read_csv(ART / "company_tests.csv").set_index("claim")
    show = {"at home: big war": "at home: war with 1,000+ deaths a year (yes)", "at home: democracy": "at home: democracy (+1 SD)", "at home: personal rule, among dictatorships": "at home: personal rule (+1 SD)",
            "at home: coup attempt in the last five years": "at home: coup attempt, last 5 years (yes)", "at home: small population (weak state)": "at home: population (+1 SD)",
            "at home: low income (weak state)": "at home: income per head (+1 SD)", "abroad: has troops in a war elsewhere": "abroad: own troops in a war elsewhere (yes)", "abroad: democracy": "abroad: democracy (+1 SD)"}
    forest([odds_row(v, c.loc[k]) for k, v in show.items()], "fig_company_drivers.png", "What goes with a government paying a military company",
           "odds ratio, 95% interval (log scale; filled: interval excludes 1)", [.1, .25, .5, 1, 2, 4, 10, 40], True, (6,))


def democracy() -> None:
    n = pd.read_csv(ART / "neighbourhood_tests.csv").set_index("claim")
    k = pd.read_csv(ART / "coding_retests.csv").query("claim == 'democracy'").set_index("coding")
    span = lambda label, r: (label, r.b, r.b - 1.96 * r.se, r.b + 1.96 * r.se)
    rows = [span("as first estimated", n.loc["democracy, as in step 03"]),
            span("threat, wars next door, neighbours' regimes fixed", n.loc["democracy, with neighbourhood held fixed"]),
            span("same decade, war status and similar threat", n.loc["democracy, same decade, same war status, similar threat"]),
            *(span(f"policies sorted by {i}" if i.startswith("coder") else f"policies sorted, {i}", r) for i, r in k.drop("coder A").iterrows())]
    forest(rows, "fig_democracy_checks.png", "Democracy and recruiting foreigners to fight, under every check", "change in log odds from lowest to highest democracy score, 95% interval",
           [-8, -6, -4, -2, 0, 2], False, (1, 3))


def wagner() -> None:
    t = pd.read_csv(ART / "wagner_after.csv")
    t = t[t.measure.eq("civilians killed by the government and its allies")].sort_values("log_change", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(t))
    ax.hlines(y, t.median_change_of_comparisons, t.log_change, color=GRID, lw=2)
    ax.plot(t.median_change_of_comparisons, y, "o", ms=8, color=BLUE, label="median of comparable African country-months")
    ax.plot(t.log_change, y, "o", ms=8, color=ORANGE, label="country that took the Russians in")
    ax.axvline(0, color=SOFT, lw=1)
    ax.set_yticks(y, [f"{c} ({a[:4]})" for c, a in zip(t.country, t.arrived)])
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(-2.5, 2.5)
    ax.set_xlabel("change in log(1 + deaths a month), two years after against two years before")
    ax.set_title("Civilians killed by the government and its allies, after Wagner or the Africa Corps arrived", x=0)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
    save(fig, "fig_wagner_after.png")


if __name__ == "__main__":
    rates(), drivers(), democracy(), wagner()
