"""P2 step 6: initiator effects.

1. How do initiators fare, overall and by era?
2. Do initiators pick weaker targets? (Share of wars in which the initiator's side was the
   stronger one beforehand.)
3. Does the initiator's edge depend on being stronger? Win rates for stronger and weaker
   initiators.
4. Who bleeds more: battle deaths of the initiator's side against the target's.

Reads data/processed/war_sides.csv.
Writes artifacts/initiator_outcomes.csv, initiator_selection.csv, initiator_by_strength.csv,
initiator_deaths.csv, fig_initiator_by_era.png.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
core = importlib.import_module("04_core")
ART = core.ART
INDS = ("cinc", "gdp", "milex", "milper")
BLUE, RED, GREY = "#2a6f97", "#bc4749", "#9a9a9a"


def main() -> None:
    s = core.load()
    d = s[s["decided"]]

    rows = []
    for label, g in [("all", s)] + [(e, g) for e, g in s.groupby("era")]:
        c = g["result"].value_counts()
        w, l, n = int(c.get("initiator wins", 0)), int(c.get("target wins", 0)), int(c.get("no decision", 0))
        rows.append({"wars": label, "n": len(g), "initiator_wins": w, "target_wins": l, "no_decision": n,
                     "win_share_of_all": w / len(g), "win_share_of_decided": w / (w + l),
                     "p_decided_vs_half": stats.binomtest(w, w + l, 0.5).pvalue})
    out = pd.DataFrame(rows)
    out.to_csv(ART / "initiator_outcomes.csv", index=False)
    print(out.round(3).to_string(index=False))

    rows = []
    for ind in INDS:
        x = s[f"{ind}_init_logratio"].dropna()
        x = x[x != 0]
        k = int((x > 0).sum())
        rows.append({"indicator": core.NAMES[ind], "n_wars": len(x), "initiator_stronger": k, "share": k / len(x),
                     "p_vs_half": stats.binomtest(k, len(x), 0.5).pvalue,
                     "median_ratio_initiator_to_target": float(np.exp(x.median()))})
    sel = pd.DataFrame(rows)
    sel.to_csv(ART / "initiator_selection.csv", index=False)
    print(sel.round(3).to_string(index=False))

    rows = []
    for ind in INDS:
        x = d.dropna(subset=[f"{ind}_init_logratio"])
        strong, weak = x[x[f"{ind}_init_logratio"] > 0], x[x[f"{ind}_init_logratio"] < 0]
        t = [[int(strong["init_won"].sum()), int((1 - strong["init_won"]).sum())],
             [int(weak["init_won"].sum()), int((1 - weak["init_won"]).sum())]]
        rows.append({"indicator": core.NAMES[ind], "n_stronger_initiators": len(strong), "win_share_stronger": strong["init_won"].mean(),
                     "n_weaker_initiators": len(weak), "win_share_weaker": weak["init_won"].mean(),
                     "p": stats.fisher_exact(t).pvalue,
                     "p_weaker_initiators_vs_half": stats.binomtest(t[1][0], len(weak), 0.5).pvalue})
    bs = pd.DataFrame(rows)
    bs.to_csv(ART / "initiator_by_strength.csv", index=False)
    print(bs.round(3).to_string(index=False))

    rows = []
    for label, g in [("all wars", s)] + [(r, g) for r, g in s.groupby("result")]:
        fewer = int((g["deaths_initiator"] < g["deaths_target"]).sum())
        ties = int((g["deaths_initiator"] == g["deaths_target"]).sum())
        rows.append({"wars": label, "n": len(g), "initiator_lost_fewer": fewer, "share": fewer / (len(g) - ties),
                     "p_vs_half": stats.binomtest(fewer, len(g) - ties, 0.5).pvalue,
                     "median_deaths_initiator": g["deaths_initiator"].median(), "median_deaths_target": g["deaths_target"].median(),
                     "median_ratio_target_to_initiator": (g["deaths_target"] / g["deaths_initiator"]).median()})
    de = pd.DataFrame(rows)
    de.to_csv(ART / "initiator_deaths.csv", index=False)
    print(de.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4.2))
    eras = out[out["wars"] != "all"]
    bottom = np.zeros(len(eras))
    for col, color, name in (("initiator_wins", BLUE, "Initiator wins"), ("target_wins", RED, "Target wins"), ("no_decision", GREY, "No decision")):
        v = (eras[col] / eras["n"]).to_numpy()
        ax.bar(eras["wars"] + "\n(n=" + eras["n"].astype(str) + ")", v, bottom=bottom, color=color, label=name)
        bottom += v
    ax.set_ylim(0, 1), ax.set_ylabel("Share of wars"), ax.legend(frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.15))
    ax.set_title("Starting a war has paid less over time")
    fig.savefig(ART / "fig_initiator_by_era.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
