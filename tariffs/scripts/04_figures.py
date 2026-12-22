"""Figures for the tariffs notebook: one plot per file, absolute scales."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ART = Path(__file__).resolve().parents[1] / "artifacts"
COL = {"heavy": "#2a78d6", "comparison": "#eb6834", "services": "#6b7280"}
LAB = {"heavy": "Goods bought online\n(clothes, electronics, furniture)", "comparison": "Food and drink", "services": "Local services"}


def lines(df, col, ylabel, title, name, ymax, offsets=None):
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for g in ["services", "comparison", "heavy"]:
        d = df[df.group == g].sort_values("year")
        ax.plot(d.year, d[col], color=COL[g], lw=2)
        dy = (offsets or {}).get(g, 0)
        ax.text(d.year.iloc[-1] + .25, d[col].iloc[-1] + dy, LAB[g], color="#222222", va="center", fontsize=9)
        ax.plot(d.year.iloc[-1], d[col].iloc[-1], "o", color=COL[g], ms=5)
    ax.set_xlim(2004, 2019)
    ax.set_ylim(0, ymax)
    ax.set_xticks(range(2004, 2020, 3))
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(axis="y", color="#e5e7eb", lw=.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.savefig(ART / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    s = pd.read_csv(ART / "spread_by_year.csv")
    s = s[s.year.between(2004, 2019)]
    lines(s, "sd_log_price", "Spread across 30 countries (SD of log price level)",
          "Prices differ least for goods that ship, and all three kinds grew more alike", "fig_price_spread.png", .6)
    lines(s, "sd_log_income_over_price", "Spread across 30 countries (SD of log income over price)",
          "What an income buys differs most for goods that ship", "fig_buying_power_spread.png", .8,
          offsets={"heavy": .035, "comparison": -.025})
    y = pd.read_csv(ART / "price_income_slopes_by_year.csv")
    y = y[y.year.between(2004, 2019)].melt(id_vars=["year", "countries"], var_name="group", value_name="slope")
    lines(y, "slope", "Rise in price for each 1% more income, in %",
          "Prices of goods that ship barely follow local income; services follow it closely", "fig_price_income_slope.png", .8)


if __name__ == "__main__":
    main()
