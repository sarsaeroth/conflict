"""Sabotage step 09: figures for the notebook (one plot per file, absolute scales).

Reads artifacts/ and data/processed/incidents.csv. Writes artifacts/fig_revisions.png,
fig_tiers_by_year.png, fig_answer_by_tier.png, fig_trigger_null.png.
(fig_targeting.png and fig_answer_speed.png come from steps 03 and 07.)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC, ART = ROOT / "data" / "processed", ROOT / "artifacts"


def save(fig, name: str) -> None:
    fig.savefig(ART / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    r = pd.read_csv(ART / "revisions_by_year.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.arange(len(r))
    ax.bar(x - 0.2, r["in_2024_edition"], 0.4, label="December 2024 edition")
    ax.bar(x + 0.2, r["in_2026_edition"], 0.4, label="January 2026 edition")
    ax.set_xticks(x, r["year"].astype(str))
    ax.set(ylim=(0, 80), ylabel="events listed for that year", title="The same years, counted a year apart")
    ax.legend(frameon=False)
    save(fig, "fig_revisions.png")

    d = pd.read_csv(PROC / "incidents.csv")
    s = d[d["in_scope"] & d["clean"]]
    t = s.groupby(["year", "tier"]).size().unstack(fill_value=0).reindex(columns=list("ABCD"), fill_value=0)
    labels = {"A": "A  violence to persons", "B": "B  destruction or damage", "C": "C  interference, no damage", "D": "D  means acquired, not used"}
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bottom = np.zeros(len(t))
    for k in "ABCD":
        ax.bar(t.index.astype(str), t[k], bottom=bottom, label=labels[k])
        bottom += t[k].to_numpy()
    ax.set(ylim=(0, 40), ylabel="events (clean, in scope)", title="Kind of act by year (2025 is incomplete)")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "fig_tiers_by_year.png")

    b = pd.read_csv(ART / "lens_response_by_tier.csv").set_index("answer")
    kinds = ["violence or destruction (A, B)", "interference without damage (C)", "means acquired, not used (D)"]
    names = {"named_russia": "official names Russia", "arrests": "arrests", "convicted": "conviction", "outward_response": "step aimed at Russia"}
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(names))
    for i, k in enumerate(kinds):
        ax.bar(x + (i - 1) * 0.27, [b.loc[a, k] for a in names], 0.27, label=f"{k}, n={int(b.iloc[0][k + ' n'])}")
    ax.set_xticks(x, list(names.values()))
    ax.set(ylim=(0, 1), ylabel="share of events", title="How each kind of act is answered")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig_answer_by_tier.png")

    n = pd.read_csv(ART / "lens_trigger_null.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.hist(n["simulated_total"], bins=np.arange(-0.5, n["simulated_total"].max() + 1.5), density=True, color="0.7", label="if timing were unrelated (10,000 shifts)")
    ax.axvline(n["observed"].iloc[0], color="C3", lw=2, label="observed")
    ax.set(ylim=(0, 0.15), xlabel="military aid announcements in the 30 days before the acts", ylabel="share of shifts",
           title="Acts do not follow the target's aid announcements")
    ax.legend(frameon=False)
    save(fig, "fig_trigger_null.png")


if __name__ == "__main__":
    main()
