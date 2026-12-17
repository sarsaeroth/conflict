"""Drafting step 29: figures on foreigners in place of citizens, drawn from artifacts/. One plot per file."""
from __future__ import annotations

from importlib import import_module

import pandas as pd

F = import_module("08_figures")
plt, ART, BLUE, ORANGE, SOFT, GRID, INK = F.plt, F.ART, F.BLUE, F.ORANGE, F.SOFT, F.GRID, F.INK


def bars(names: list[str], values: list[float], notes: list[str], colours: list[str], limit: float, xlabel: str, title: str, file: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    ax.barh(range(len(names)), values, color=colours, height=.55)
    for i, (v, n) in enumerate(zip(values, notes)):
        ax.text(v + limit * .012, i, n, va="center", fontsize=9.5, color=INK)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlim(0, limit)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    F.save(fig, file)


def main() -> None:
    t = pd.read_csv(ART / "draft_or_foreigners_rates.csv").query("war == 1").set_index("no_draft")
    bars(["draft in force", "no draft"], [t.fighters_per_1000[0], t.fighters_per_1000[1]],
         [f"{int(t.fighters[k])} starts in {int(t.country_years[k]):,} country-years" for k in (0, 1)], [BLUE, ORANGE], 30,
         "new policies to recruit foreign fighters, per 1,000 country-years at war", "States at war recruited foreigners more often when they had a draft", "fig_draft_or_foreigners.png")
    c = pd.read_csv(ART / "stop_list_tests.csv").iloc[0]
    other = c.countries - c.listed
    bars(["on the stop-list", "not on it"], [100 * c.listed_moved_up / c.listed, 100 * c.unlisted_moved_up / other],
         [f"{int(c.listed_moved_up)} of {int(c.listed)}", f"{int(c.unlisted_moved_up)} of {int(other)}"], [ORANGE, BLUE], 100,
         "per cent of countries that moved to a higher size range during 2026", "Recruiting grew less in countries on the stop-list", "fig_stop_list.png")


if __name__ == "__main__":
    main()
