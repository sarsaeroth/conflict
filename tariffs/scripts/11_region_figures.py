"""Figures for the regional price tests: one plot per file, absolute scales."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ART = Path(__file__).resolve().parents[1] / "artifacts"
COL = {"heavy": "#2a78d6", "comparison": "#eb6834", "services": "#6b7280"}
LAB = {"heavy": "Goods bought online\n(clothes, electronics, furniture, books)", "comparison": "Food and drink", "services": "Local services"}


def slopes():
    t = pd.read_csv(ART / "h10_tests.csv").set_index("quantity").value
    names = {"heavy": "online-heavy goods", "comparison": "food", "services": "services"}
    kinds = [("", "All shops"), (", chains only", "Chains"), (", independents only", "Independent shops")]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for i, (suffix, label) in enumerate(kinds):
        for j, g in enumerate(["heavy", "comparison", "services"]):
            v = t[f"slope, {names[g]}{suffix}"]
            ax.bar(i + (j - 1) * .26, v, width=.24, color=COL[g], label=LAB[g].replace("\n", " ") if i == 0 else None)
            ax.text(i + (j - 1) * .26, v + (.012 if v >= 0 else -.03), f"{v:.2f}", ha="center", fontsize=8, color="#222222")
    ax.axhline(0, color="#6b7280", lw=.8)
    ax.set_xticks(range(3), [k[1] for k in kinds])
    ax.set_ylim(-.1, .6)
    ax.set_ylabel("Rise in shop price for each 1% more regional income, in %")
    ax.set_title("In the UK it is food, sold by national chains, whose price ignores local income", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", color="#e5e7eb", lw=.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.savefig(ART / "fig_uk_price_income_slope.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def spread():
    """Spread across regions as a multiple of the spread the same shops give with region labels shuffled."""
    d = pd.read_csv(ART / "uk_spread_by_year.csv")
    d["ratio"] = d.mean_raw / d.placebo_raw
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    offsets = {"heavy": -.14, "comparison": .14, "services": 0}
    for g in ["services", "comparison", "heavy"]:
        q = d[d.group == g].sort_values("year")
        ax.plot(q.year, q.ratio, color=COL[g], lw=2)
        ax.plot(q.year.iloc[-1], q.ratio.iloc[-1], "o", color=COL[g], ms=5)
        ax.text(q.year.iloc[-1] + .15, q.ratio.iloc[-1] + offsets[g], LAB[g].replace("\n", " "), color="#222222", va="center", fontsize=9)
    ax.axhline(1, color="#6b7280", lw=.8, ls="--")
    ax.text(2012.6, 1.3, "dashed line at 1: no more than chance", fontsize=8, color="#6b7280")
    ax.set_xlim(2010, 2019)
    ax.set_ylim(0, 4)
    ax.set_xticks(range(2010, 2020, 3))
    ax.set_ylabel("Spread of prices across the 12 regions,\nas a multiple of what chance alone gives")
    ax.set_title("Only services differ in price between UK regions by more than chance", loc="left", fontsize=11)
    ax.grid(axis="y", color="#e5e7eb", lw=.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.savefig(ART / "fig_uk_spread.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    slopes()
    spread()
