"""P2 step 7: how irrational do wars look afterwards, for attacker and defender?

Fearon (1995): war is costly, so some bargain both sides preferred to fighting always
existed; war needs an explanation such as private information (each side misjudges the
other) or a commitment problem (a rising rival cannot promise restraint, so the declining
side fights now). This script asks what the record shows after the fact.

1. Regret. For the initiator, starting the war was a mistake in hindsight if it lost or got
   no decision. For the target, resisting ended in defeat when the initiator won.
2. Cost. Battle deaths as a share of pre-war armed forces and of population, by role and
   outcome; and how often the winner lost more men than the loser.
3. Was the outcome knowable? How well pre-war ratios rank winners above losers (AUC), and
   how often the side that lost was the weaker one beforehand. If outcomes were obvious in
   advance, the weaker side should have conceded, so wars that are fought should be the
   uncertain ones.
4. Upsets. Wars the stronger side lost: are they longer and bloodier?
5. Commitment. Was the target gaining on the initiator over the five years before the
   war? A preventive war predicts yes.

Deaths are battle deaths of military personnel only (COW); civilian deaths and economic
costs are not included here (see step 8 for GDP).

Reads data/processed/war_sides.csv, wars.csv, nmc.csv.
Writes artifacts/fearon_regret.csv, fearon_costs.csv, fearon_predictability.csv,
fearon_upsets.csv, fearon_power_shift.csv, fig_regret.png, fig_war_costs.png.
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
ART, PROC = core.ART, core.PROC
BLUE, RED, GREY = "#2a6f97", "#bc4749", "#9a9a9a"
SHIFT_YEARS = 5


def auc(score: pd.Series, won: pd.Series) -> float:
    """Chance that a randomly chosen winning initiator had a larger ratio than a losing one."""
    u = stats.mannwhitneyu(score[won == 1], score[won == 0]).statistic
    return u / ((won == 1).sum() * (won == 0).sum())


def power_shift(s: pd.DataFrame) -> pd.DataFrame:
    wars, nmc = pd.read_csv(PROC / "wars.csv"), pd.read_csv(PROC / "nmc.csv")
    cinc = nmc.set_index(["ccode", "year"])["cinc"]
    rows = []
    for r in s.itertuples():
        g = wars[wars["war_num"] == r.war_num]
        tot = {}
        for when in (r.start_year - 1 - SHIFT_YEARS, r.start_year - 1):
            for side in (1, 2):
                members = g.loc[g["side"] == side, "ccode"].unique()
                # only members measured in both years, so the comparison is like for like
                both = [c for c in members if (c, r.start_year - 1 - SHIFT_YEARS) in cinc.index and (c, r.start_year - 1) in cinc.index]
                tot[(when, side)] = sum(cinc[(c, when)] for c in both) if both else np.nan
        i, t = r.initiator_side, 3 - r.initiator_side
        early = tot[(r.start_year - 1 - SHIFT_YEARS, i)] / tot[(r.start_year - 1 - SHIFT_YEARS, t)]
        late = tot[(r.start_year - 1, i)] / tot[(r.start_year - 1, t)]
        rows.append({"war_num": r.war_num, "shift": np.log(late / early) if early > 0 and late > 0 else np.nan})
    return s.merge(pd.DataFrame(rows), on="war_num")


def main() -> None:
    s = core.load()
    d = s[s["decided"]]

    # 1. regret
    n = len(s)
    c = s["result"].value_counts()
    regret = pd.DataFrame([
        {"side": "initiator", "outcome": "won", "wars": c["initiator wins"], "share": c["initiator wins"] / n},
        {"side": "initiator", "outcome": "no decision", "wars": c["no decision"], "share": c["no decision"] / n},
        {"side": "initiator", "outcome": "lost", "wars": c["target wins"], "share": c["target wins"] / n},
        {"side": "target", "outcome": "won", "wars": c["target wins"], "share": c["target wins"] / n},
        {"side": "target", "outcome": "no decision", "wars": c["no decision"], "share": c["no decision"] / n},
        {"side": "target", "outcome": "lost", "wars": c["initiator wins"], "share": c["initiator wins"] / n}])
    regret.to_csv(ART / "fearon_regret.csv", index=False)
    print(regret.round(3).to_string(index=False))

    # 2. costs. milper and tpop are in thousands.
    rows = []
    for role, other in (("initiator", "target"), ("target", "initiator")):
        for outcome, mask in (("won", s["result"] == f"{role} wins"), ("no decision", s["result"] == "no decision"),
                              ("lost", s["result"] == f"{other} wins"), ("all", s["result"].notna())):
            g = s[mask]
            forces = (g[f"deaths_{role}"] / (g[f"milper_{role}"] * 1000)).replace([np.inf], np.nan)
            pop = g[f"deaths_{role}"] / (g[f"tpop_{role}"] * 1000)
            rows.append({"side": role, "outcome": outcome, "n": len(g), "median_deaths": g[f"deaths_{role}"].median(),
                         "median_deaths_share_of_prewar_forces": forces.median(),
                         "share_losing_over_10pct_of_forces": (forces > 0.10).mean(),
                         "median_deaths_per_100k_population": pop.median() * 1e5})
    costs = pd.DataFrame(rows)
    winner_more = int(((d["result"] == "initiator wins") & (d["deaths_initiator"] > d["deaths_target"])
                       | (d["result"] == "target wins") & (d["deaths_target"] > d["deaths_initiator"])).sum())
    costs.loc[len(costs)] = {"side": "winner lost more men than the loser", "outcome": "decided wars", "n": len(d),
                             "share_losing_over_10pct_of_forces": np.nan, "median_deaths": np.nan,
                             "median_deaths_share_of_prewar_forces": winner_more / len(d)}
    costs.to_csv(ART / "fearon_costs.csv", index=False)
    print(costs.round(4).to_string(index=False))

    # 3. was the outcome knowable?
    rows = []
    for ind in ("cinc", "gdp", "milex", "milper"):
        x = d.dropna(subset=[f"{ind}_init_logratio"])
        r = x[f"{ind}_init_logratio"]
        lost_init, lost_targ = x[x["init_won"] == 0], x[x["init_won"] == 1]
        rows.append({"indicator": core.NAMES[ind], "n_wars": len(x), "auc": auc(r, x["init_won"]),
                     "losing_initiators": len(lost_init),
                     "losing_initiators_weaker_beforehand": (lost_init[f"{ind}_init_logratio"] < 0).mean(),
                     "losing_targets": len(lost_targ),
                     "losing_targets_weaker_beforehand": (lost_targ[f"{ind}_init_logratio"] > 0).mean(),
                     "losing_targets_outmatched_2_to_1": (lost_targ[f"{ind}_init_logratio"] > np.log(2)).mean()})
    pred = pd.DataFrame(rows)
    pred.to_csv(ART / "fearon_predictability.csv", index=False)
    print(pred.round(3).to_string(index=False))

    # 4. upsets: the side stronger on the composite index lost
    x = d.dropna(subset=["cinc_init_logratio"]).copy()
    x["upset"] = (x["cinc_init_logratio"] > 0) != (x["init_won"] == 1)
    x["deaths_total"] = x["deaths_initiator"] + x["deaths_target"]
    rows = []
    for col, label in (("days", "duration in days"), ("deaths_total", "battle deaths, both sides")):
        a, b = x[x["upset"]][col], x[~x["upset"]][col]
        rows.append({"measure": label, "n_upsets": len(a), "median_upsets": a.median(), "n_expected": len(b),
                     "median_expected": b.median(), "p": stats.mannwhitneyu(a, b).pvalue})
    ups = pd.DataFrame(rows)
    ups.to_csv(ART / "fearon_upsets.csv", index=False)
    print(ups.round(3).to_string(index=False))

    # 5. commitment: was the target gaining on the initiator before the war?
    ps = power_shift(s).dropna(subset=["shift"])
    rows = []
    for label, g in [("all wars", ps)] + [(r, g) for r, g in ps.groupby("result")] + [(e, g) for e, g in ps.groupby("era")]:
        k = int((g["shift"] < 0).sum())
        rows.append({"wars": label, "n": len(g), "target_was_gaining": k, "share": k / len(g),
                     "p_vs_half": stats.binomtest(k, len(g), 0.5).pvalue,
                     "median_change_in_initiator_to_target_ratio": float(np.exp(g["shift"].median()) - 1)})
    sh = pd.DataFrame(rows)
    sh.to_csv(ART / "fearon_power_shift.csv", index=False)
    print(sh.round(3).to_string(index=False))

    # figures
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bottom = np.zeros(2)
    for outcome, color in (("won", BLUE), ("no decision", GREY), ("lost", RED)):
        v = regret[regret["outcome"] == outcome].set_index("side").loc[["initiator", "target"], "share"].to_numpy()
        ax.bar(["Initiator", "Target"], v, bottom=bottom, color=color, label=outcome.capitalize())
        for i, (b, h) in enumerate(zip(bottom, v)):
            ax.text(i, b + h / 2, f"{h:.0%}", ha="center", va="center", color="white", fontsize=11)
        bottom += v
    ax.set_ylim(0, 1), ax.set_ylabel(f"Share of wars (n={n})"), ax.legend(frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    ax.set_title("How each side's war ended")
    fig.savefig(ART / "fig_regret.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    c2 = costs[costs["outcome"].isin(["won", "no decision", "lost"])]
    xpos = np.arange(3)
    for k, (role, color) in enumerate((("initiator", BLUE), ("target", RED))):
        v = c2[c2["side"] == role].set_index("outcome").loc[["won", "no decision", "lost"], "median_deaths_share_of_prewar_forces"]
        ax.bar(xpos + (k - 0.5) * 0.4, v, 0.4, color=color, label=role.capitalize())
        for xx, h in zip(xpos + (k - 0.5) * 0.4, v):
            ax.text(xx, h + 0.02, f"{h:.1%}", ha="center", fontsize=9)
    ax.set_xticks(xpos, ["Won", "No decision", "Lost"])
    ax.set_ylim(0, 1), ax.set_ylabel("Median battle deaths as a share of pre-war armed forces"), ax.legend(frameon=False)
    ax.set_title("What the war cost each side in soldiers")
    fig.savefig(ART / "fig_war_costs.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
