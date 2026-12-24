"""Figure for the tax-change tests: how much of a tax change reaches prices, by month around the change."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ART = Path(__file__).resolve().parents[1] / "artifacts"
COL = {"up": "#2a78d6", "down": "#eb6834"}
LAB = {"up": "Tax increases", "down": "Tax cuts"}


def main():
    d = pd.read_csv(ART / "passthrough_by_month.csv")
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for k, shift in [("up", -.06), ("down", .06)]:
        q = d[d.direction == k].sort_values("month")
        ax.errorbar(q.month + shift, q.b, yerr=2.04 * q.se, color=COL[k], lw=2, marker="o", ms=5, capsize=3, elinewidth=1)
        ax.text(3.3, q.b.iloc[-1] + (.05 if k == "down" else -.05), LAB[k], color="#222222", va="center", fontsize=9)
    ax.axhline(0, color="#6b7280", lw=.8)
    ax.set_ylim(-.25, 1)
    ax.set_xlim(-3.4, 3.4)
    ax.set_xticks(range(-3, 4))
    ax.set_xlabel("Months from the tax change")
    ax.set_ylabel("Share of the tax change in that month's price change")
    ax.set_title("A tax change reaches prices in the month it takes effect, and only in part", loc="left", fontsize=11)
    ax.grid(axis="y", color="#e5e7eb", lw=.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.savefig(ART / "fig_passthrough_by_month.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
