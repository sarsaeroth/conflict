"""Training step 10: figures for the notebook, drawn from artifacts/ only. One plot per file; one scale per kind of quantity."""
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


def dots(ax, y, b, se, colour, label=None) -> None:
    ax.errorbar(b, y, xerr=1.96 * np.asarray(se), fmt="o", color=colour, ms=7, lw=2, capsize=0, label=label)


def chosen() -> None:
    t = pd.read_csv(ART / "selection_tests.csv")
    cases = list(dict.fromkeys(t.case))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for k, (pred, colour, label, sign) in enumerate((("UN voting distance from the provider", BLUE, "votes with the provider at the UN", -1), ("provider's share of the country's trade", ORANGE, "trades more with the provider", 1))):
        s = t[t.predictor.eq(pred)].set_index("case").loc[cases]
        dots(ax, np.arange(len(cases)) + (k - .5) * .28, sign * s.b, s.se, colour, label)
    ax.axvline(0, color=GRID, lw=1)
    ax.set_yticks(range(len(cases)), cases)
    ax.invert_yaxis()
    ax.set_xlim(-0.6, 1.2)
    ax.set_xlabel("more training or support, in standard deviations, per standard deviation (bars: 95% interval)")
    ax.set_title("Who is chosen: states that vote alike, or states that trade more?")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fig_who_is_chosen.png")


def votes() -> None:
    t = pd.read_csv(ART / "programme_tests.csv")
    pick = [("M1 IMET officers, 1970-2009", "imet_officers", "IMET officers,\n1970-2009"), ("M2 by place of training, 1999-2016", "in_us", "trained in the US,\n1999-2016"),
            ("M2 by place of training, 1999-2016", "at_home", "trained at home,\n1999-2016"), ("M3 by programme aim, 1999-2016", "norms_aim", "programmes with a\nnorms aim, 1999-2016")]
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, (window, colour, label) in enumerate((("five years before (check)", ORANGE, "over the five years before"), ("next five years", BLUE, "over the next five years"))):
        rows = [t[t.test.eq(a) & t.trainees.eq(b) & t.window.eq(window)].iloc[0] for a, b, _ in pick]
        dots(ax, np.arange(len(pick)) + (k - .5) * .28, [r.b for r in rows], [r.se for r in rows], colour, label)
    ax.axvline(0, color=GRID, lw=1)
    ax.set_yticks(range(len(pick)), [p[2] for p in pick])
    ax.invert_yaxis()
    ax.set_xlim(-0.15, 0.15)
    ax.set_xlabel("change in UN voting distance from the US, in standard deviations, per standard deviation of training\n(left of zero: moved toward the US)")
    ax.set_title("Votes move toward the US before training, not after")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fig_votes_before_after.png")


def arms() -> None:
    t = pd.read_csv(ART / "arms_tests.csv")
    pick = [("R1 IMET officers 1970-2009: US share", "US share,\nIMET officers 1970-2009"), ("R2 all trainees 1999-2018: US share", "US share,\nall trainees 1999-2018"),
            ("R3 IMET officers 1970-2009: Soviet or Russian share", "Soviet or Russian share,\nIMET officers 1970-2009"), ("IMET officers 1970-2009: Chinese share", "Chinese share,\nIMET officers 1970-2009")]
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, (window, colour, label) in enumerate((("five years before (check)", ORANGE, "over the five years before"), ("next five years", BLUE, "over the next five years"))):
        rows = [t[t.test.eq(a) & t.window.eq(window)].iloc[0] for a, _ in pick]
        dots(ax, np.arange(len(pick)) + (k - .5) * .28, [100 * r.b for r in rows], [100 * r.se for r in rows], colour, label)
    ax.axvline(0, color=GRID, lw=1)
    ax.set_yticks(range(len(pick)), [p[1] for p in pick])
    ax.invert_yaxis()
    ax.set_xlim(-10, 10)
    ax.set_xlabel("change in the supplier's share of arms imports, percentage points, per standard deviation of training")
    ax.set_title("Arms: the US share rises with training and the Soviet or Russian share falls")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fig_arms_share.png")


def near_russia() -> None:
    t = pd.read_csv(ART / "protection_near_russia_by_year.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    for col, colour in (("Ukraine and Georgia", BLUE), ("the other eleven", ORANGE)):
        ax.plot(t.year, t[col], color=colour, lw=2)
        ax.text(t.year.iloc[-1] + .2, t[col].iloc[-1], col, color=INK, va="center", fontsize=9.5)
    ax.axvline(2014, color=GRID, lw=1)
    ax.text(2014.1, 7600, "Crimea", color=SOFT, fontsize=9)
    ax.set_ylim(0, 8000)
    ax.set_xlim(1999, 2022.5)
    ax.set_xticks(range(2000, 2019, 3))
    ax.set_ylabel("people trained by the US in the year")
    ax.set_title("Russia's non-NATO neighbours: the rise after 2014 is Ukraine and Georgia")
    save(fig, "fig_near_russia.png")


def coups() -> None:
    t = pd.read_csv(ART / "coup_tests.csv").set_index("test")
    pick = [("within country, any IMET students the year before", "IMET officers 1970-2009,\nall years"), ("any IMET students, without the five years after an attempt (added after results)", "IMET officers 1970-2009,\nwithout the five years\nafter an earlier attempt")]
    fig, ax = plt.subplots(figsize=(8, 3))
    rows = [t.loc[a] for a, _ in pick]
    dots(ax, range(len(pick)), [100 * r.b for r in rows], [100 * r.se for r in rows], BLUE)
    ax.axvline(0, color=GRID, lw=1)
    ax.set_yticks(range(len(pick)), [p[1] for p in pick])
    ax.set_ylim(1.5, -.5)
    ax.set_xlim(-3, 5)
    ax.set_xlabel("change in the yearly chance of a military-backed coup attempt, percentage points,\nwhen any officers were trained the year before (same country, other years as the comparison)")
    ax.set_title("Coups: the link with training sits in the years just after an earlier attempt")
    save(fig, "fig_coups.png")


def cut_off() -> None:
    t = pd.read_csv(ART / "cut_off_votes_by_year.csv")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.axvspan(2003.5, 2006.8, color=GRID, alpha=.6, lw=0)
    ax.text(2005.15, .25, "officer training\ncut off", ha="center", color=SOFT, fontsize=9)
    ax.plot(t.year, t.cut_states, color=ORANGE, lw=2, marker="o", ms=4, label="twelve states cut off in 2003")
    ax.plot(t.year, t.rest_of_region, color=BLUE, lw=2, marker="o", ms=4, label="rest of Latin America and the Caribbean")
    ax.set_ylim(0, 4)
    ax.set_xticks(range(1994, 2011, 2))
    ax.set_ylabel("distance from the US in UN votes\n(ideal points; 0 = votes as the US does)")
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2)
    ax.set_title("The 2003 cut-off: the cut states and their neighbours vote alike before and after")
    save(fig, "fig_cut_off.png")


def instruments() -> None:
    t = pd.read_csv(ART / "instruments_follow_tests.csv")
    names = {"officers": "officers trained", "arms": "arms delivered", "troops": "troops stationed", "exercises": "exercises held", "pact": "defence pact"}
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, (key, name) in enumerate(names.items()):
        before = t[t.test.eq(f"{key}: UN votes")].iloc[0]
        after = t[t.test.str.match(rf"I\d {key}:")].iloc[0]
        dots(ax, i - .15, before.b, before.se, ORANGE, "five years before" if i == 0 else None)
        dots(ax, i + .15, after.b, after.se, BLUE, "five years after" if i == 0 else None)
    ax.axvline(0, color=GRID, lw=1)
    ax.set_yticks(range(len(names)), list(names.values()))
    ax.set_ylim(len(names) - .5, -.5)
    ax.set_xlim(-.2, .2)
    ax.set_xlabel("change in distance from the US in UN votes, in standard deviations, per standard deviation more of the instrument\n(left of zero = moving toward the US; all five in one model, 1980-2009)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.32), ncol=2)
    ax.set_title("No instrument of US support is followed by closer UN voting")
    save(fig, "fig_instruments.png")


def main() -> None:
    instruments()
    cut_off()
    chosen()
    votes()
    arms()
    near_russia()
    coups()


if __name__ == "__main__":
    main()
