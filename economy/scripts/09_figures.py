"""P2 step 9: figures for the notebook that the analysis scripts do not draw themselves.
One plot per file, shares on a 0-1 axis.

Also collects the headline tests and applies a Benjamini-Hochberg correction across them.

Reads artifacts/*.csv written by steps 4-8.
Writes artifacts/fig_stronger_side.png, fig_short_long.png, headline_tests_adjusted.csv.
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

    # headline tests, corrected together
    core, mod = pd.read_csv(ART / "core_stronger_side.csv"), pd.read_csv(ART / "core_models.csv")
    dur, io = pd.read_csv(ART / "duration_outcomes.csv", index_col=0), pd.read_csv(ART / "initiator_outcomes.csv")
    sel, bys = pd.read_csv(ART / "initiator_selection.csv"), pd.read_csv(ART / "initiator_by_strength.csv")
    ups, shift = pd.read_csv(ART / "fearon_upsets.csv"), pd.read_csv(ART / "fearon_power_shift.csv")
    eco, dth = pd.read_csv(ART / "economy_gap_tests.csv"), pd.read_csv(ART / "initiator_deaths.csv")
    allw = core[core["sample"] == "all decided wars with data"].set_index("indicator")
    one = mod[mod["sample"] == "all decided wars with data"].set_index("term")
    md = m.set_index(["indicator", "wars"]) if False else pd.read_csv(ART / "duration_models.csv").set_index(["indicator", "wars"])
    tests = [
        ("Side with more GDP wins more than half", allw.loc["GDP", "p"]),
        ("Side with more military spending wins more than half", allw.loc["military spending", "p"]),
        ("Side with more military personnel wins more than half", allw.loc["military personnel", "p"]),
        ("GDP ratio raises initiator's odds", one.loc["GDP: odds ratio per doubling", "p"]),
        ("Military-spending ratio raises initiator's odds", one.loc["military spending: odds ratio per doubling", "p"]),
        ("GDP ratio matters less in long wars", md.loc[("GDP", "difference, long against short"), "logit_p"]),
        ("Military-spending ratio matters less in long wars", md.loc[("military spending", "difference, long against short"), "logit_p"]),
        ("Initiators win fewer long wars", dur.loc["under a year vs longer: Fisher p", "initiator_win_share"]),
        ("Initiators win more than half of decided wars", io.set_index("wars").loc["all", "p_decided_vs_half"]),
        ("Initiators are the bigger military spender", sel.set_index("indicator").loc["military spending", "p_vs_half"]),
        ("Stronger initiators (composite index) win more than weaker ones", bys.set_index("indicator").loc["CINC composite", "p"]),
        ("Initiator's side loses fewer men", dth.set_index("wars").loc["all wars", "p_vs_half"]),
        ("Upsets last longer", ups.set_index("measure").loc["duration in days", "p"]),
        ("Initiator, not target, was gaining before the war", shift.set_index("wars").loc["all wars", "p_vs_half"]),
        ("Losers' GDP below peacetime baseline five years on", eco.set_index("group").loc["outcome: lose", "p"]),
        ("All participants' GDP below peacetime baseline five years on", eco.set_index("group").loc["all participants", "p"]),
    ]
    h = pd.DataFrame(tests, columns=["test", "p"]).sort_values("p").reset_index(drop=True)
    n = len(h)
    adj = (h["p"] * n / (np.arange(n) + 1)).iloc[::-1].cummin().iloc[::-1].clip(upper=1)
    h["p_adjusted"], h["survives_at_0.05"] = adj, adj < 0.05
    h.to_csv(ART / "headline_tests_adjusted.csv", index=False)
    print(h.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
