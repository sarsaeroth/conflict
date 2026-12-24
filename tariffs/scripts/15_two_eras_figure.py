"""Figure for the two-eras comparison: spread of prices across UK regions as a multiple of chance, by year."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ART = Path(__file__).resolve().parents[1] / "artifacts"
COL = {"heavy": "#2a78d6", "comparison": "#eb6834", "services": "#6b7280"}
LAB = {"heavy": "Goods bought online", "comparison": "Food and drink", "services": "Local services"}
OFF = {"heavy": .1, "comparison": -.1, "services": 0}

d = pd.read_csv(ART / "two_eras_by_year.csv")
fig, ax = plt.subplots(figsize=(8, 4.4))
for g in ["services", "comparison", "heavy"]:
    for lo, hi in [(1988, 1995), (2010, 2019)]:
        q = d[(d.group == g) & d.year.between(lo, hi)].sort_values("year")
        ax.plot(q.year, q.ratio, color=COL[g], lw=2)
    ax.plot(q.year.iloc[-1], q.ratio.iloc[-1], "o", color=COL[g], ms=5)
    ax.text(2019.5, q.ratio.iloc[-1] + OFF[g], LAB[g], va="center", fontsize=9, color="#222222")
ax.axhline(1, color="#6b7280", lw=.8, ls="--")
ax.text(1996.3, 1.06, "dashed line at 1: no more than chance", fontsize=8, color="#6b7280")
ax.axvspan(1995.5, 2009.5, color="#f3f4f6", lw=0)
ax.text(2002.5, 3.6, "no open data\n1996 to 2009", ha="center", fontsize=8, color="#6b7280")
ax.set_xlim(1988, 2019)
ax.set_ylim(0, 4)
ax.set_xticks([1988, 1995, 2010, 2019])
ax.set_ylabel("Spread of prices across the 12 regions,\nas a multiple of what chance alone gives")
ax.set_title("Prices of goods differed between UK regions around 1990 and no longer do", loc="left", fontsize=11)
ax.grid(axis="y", color="#e5e7eb", lw=.8)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.savefig(ART / "fig_uk_two_eras.png", dpi=150, bbox_inches="tight")
