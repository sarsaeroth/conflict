"""Sabotage step 16: figures for the comparison across senders (steps 14 and 15).

Writes artifacts/fig_senders_by_tier.png (how the target handles each kind of act) and
fig_senders_named.png (who names each sender). One plot per file; shares on 0-1.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ART = Path(__file__).resolve().parents[1] / "artifacts"
TIERS = {"A": "A violence\nto persons", "B": "B destruction", "C": "C interference\nwithout damage", "D": "D means acquired,\nnot used"}


def main() -> None:
    r = pd.read_csv(ART / "across_senders_rates.csv")
    t = r[r["split"] == "tier"].set_index("group").loc[list(TIERS)]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(t)); w = 0.26
    for i, (col, lab, c) in enumerate((("named", "target named the sender state", "#4c72b0"), ("arrests", "arrests", "#dd8452"), ("answered", "step aimed at the sender", "#55a868"))):
        b = ax.bar(x + (i - 1) * w, t[col], w, label=lab, color=c)
        ax.bar_label(b, labels=[f"{v:.0%}" for v in t[col]], fontsize=8, padding=2)
    ax.set_xticks(x, [f"{TIERS[k]}\n(n={int(n)})" for k, n in zip(t.index, t["acts"])])
    ax.set_ylim(0, 1); ax.set_ylabel("share of acts")
    ax.set_title("What follows a deniable act, by kind of act (eight senders, provisional lists)")
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=3)
    fig.savefig(ART / "fig_senders_by_tier.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    s = pd.read_csv(ART / "senders_summary.csv").sort_values("units", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(s))
    b1 = ax.bar(x, s["named_by_target"], 0.6, label="named by the state that was hit", color="#4c72b0")
    ax.bar(x, s["third_state_only"], 0.6, bottom=s["named_by_target"], label="named only by a third state", color="#c44e52")
    ax.bar_label(b1, labels=[f"{v:.0%}" for v in s["named_by_target"]], fontsize=8, label_type="center", color="white")
    ax.set_xticks(x, [f"{n}\n(n={int(u)})" for n, u in zip(s["sender"], s["units"])], fontsize=8)
    ax.set_ylim(0, 1); ax.set_ylabel("share of acts")
    ax.set_title("Who names the sender (Russia's list recorded European attributions only)")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.savefig(ART / "fig_senders_named.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    print("wrote fig_senders_by_tier.png, fig_senders_named.png")


if __name__ == "__main__":
    main()
