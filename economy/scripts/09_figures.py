"""P2 step 9: figures for the notebook that the analysis scripts do not draw themselves.
One plot per file, shares on a 0-1 axis.


Reads artifacts/*.csv written by steps 4-5.
Writes artifacts/fig_stronger_side.png, fig_short_long.png.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ART = Path(__file__).resolve().parents[1] / "artifacts"
BLUE, RED, GREY = "#2a6f97", "#bc4749", "#9a9a9a"


def main() -> None:
    st = pd.read_csv(ART / "core_stronger_side.csv")
    st = st[st["sample"] == "all decided wars with data"].sort_values("share")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    color = [RED if i in ("GDP", "military spending") else GREY for i in st["indicator"]]
    ax.barh(st["indicator"] + " (n=" + st["n_wars"].astype(str) + ")", st["share"], color=color,
            xerr=[st["share"] - st["ci_low"], st["ci_high"] - st["share"]], ecolor="k", capsize=3)
    ax.axvline(0.5, color="k", ls="--", lw=1)
    ax.set_xlim(0, 1), ax.set_xlabel("Share of decided wars won by the side with more of it (95% interval)")
    ax.set_title("The stronger side usually wins, but not by much")
    fig.savefig(ART / "fig_stronger_side.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    m = pd.read_csv(ART / "duration_models.csv")
    m = m[m["wars"].isin(["under a year", "a year or more"])]
    inds = list(dict.fromkeys(m["indicator"]))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(inds))
    for k, (label, color) in enumerate((("under a year", BLUE), ("a year or more", RED))):
        g = m[m["wars"] == label].set_index("indicator").loc[inds]
        ax.bar(x + (k - 0.5) * 0.4, g["stronger_side_won"], 0.4, color=color, label=f"Wars {label}")
        for xx, h, n in zip(x + (k - 0.5) * 0.4, g["stronger_side_won"], g["n_wars"]):
            ax.text(xx, h + 0.02, f"{h:.0%}\n(n={int(n)})", ha="center", fontsize=8)
    ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.set_xticks(x, [i.capitalize() if i != "GDP" else i for i in inds])
    ax.set_ylim(0, 1), ax.set_ylabel("Share won by the side with more of it"), ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.1))
    ax.set_title("Material strength decides short wars, not long ones")
    fig.savefig(ART / "fig_short_long.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
