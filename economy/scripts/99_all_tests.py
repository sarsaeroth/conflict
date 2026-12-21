"""P2 last step (99): every headline test in one table, corrected together.

Each analysis step reports its own p-values. This collects the one test per claim that
the notebook leans on, from every analysis step, and applies a Benjamini-Hochberg correction
across all of them. A result that does not survive is reported in the notebook as such.

Reads artifacts/*.csv written by the analysis steps. Numbered 99 so that it always runs last.
Writes artifacts/headline_tests_adjusted.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ART = Path(__file__).resolve().parents[1] / "artifacts"


def read(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(ART / f"{name}.csv", **kw)


def main() -> None:
    core, mod = read("core_stronger_side"), read("core_models")
    allw = core[core["sample"] == "all decided wars with data"].set_index("indicator")
    one = mod[mod["sample"] == "all decided wars with data"].set_index("term")
    md = read("duration_models").set_index(["indicator", "wars"])
    dur, io = read("duration_outcomes", index_col=0), read("initiator_outcomes").set_index("wars")
    sel, bys = read("initiator_selection").set_index("indicator"), read("initiator_by_strength").set_index("indicator")
    ups, shift = read("fearon_upsets").set_index("measure"), read("fearon_power_shift").set_index("wars")
    eco, dth = read("economy_gap_tests").set_index("group"), read("initiator_deaths").set_index("wars")
    ramp = read("rampup_growth").set_index(["indicator", "over", "group"])
    bm = read("buildup_models").set_index(["indicator", "shift_over_years", "wars"])
    stock = read("buildup_stock").set_index(["depreciation_per_year", "wars"])
    wg = read("wartime_growth").set_index(["stage", "outcome"])
    gap = read("wartime_gap").set_index(["indicator", "year_of_war"])
    mob = read("wartime_mobilization_tests").set_index(["measure", "sample"])
    so = read("support_outcomes").set_index(["question", "group"])
    sm_, sp = read("support_models").set_index(["model", "term"]), read("support_protege").set_index("question")
    rd, rt = read("rebuilding_depletion").set_index(["indicator", "group"]), read("rebuilding_time").set_index(["indicator", "group"])
    spend = "military spending, constant prices"
    tests = [
        (4, "Side with more GDP wins more than half", allw.loc["GDP", "p"]),
        (4, "Side with more military spending wins more than half", allw.loc["military spending", "p"]),
        (4, "Side with more military personnel wins more than half", allw.loc["military personnel", "p"]),
        (4, "GDP ratio raises initiator's odds", one.loc["GDP: odds ratio per doubling", "p"]),
        (4, "Military-spending ratio raises initiator's odds", one.loc["military spending: odds ratio per doubling", "p"]),
        (5, "GDP ratio matters less in long wars", md.loc[("GDP", "difference, long against short"), "logit_p"]),
        (5, "Military-spending ratio matters less in long wars", md.loc[("military spending", "difference, long against short"), "logit_p"]),
        (5, "Initiators win fewer long wars", dur.loc["under a year vs longer: Fisher p", "initiator_win_share"]),
        (6, "Initiators win more than half of decided wars", io.loc["all", "p_decided_vs_half"]),
        (6, "Initiators are the bigger military spender", sel.loc["military spending", "p_vs_half"]),
        (6, "Stronger initiators (composite index) win more than weaker ones", bys.loc["CINC composite", "p"]),
        (6, "Initiator's side loses fewer men", dth.loc["all wars", "p_vs_half"]),
        (7, "Upsets last longer", ups.loc["duration in days", "p"]),
        (7, "Initiator, not target, was gaining before the war", shift.loc["all wars", "p_vs_half"]),
        (8, "Losers' GDP below peacetime baseline five years on", eco.loc["outcome: lose", "p"]),
        (8, "All participants' GDP below peacetime baseline five years on", eco.loc["all participants", "p"]),
        (11, "Initiators' spending grows faster than peacetime states' in the three years before", ramp.loc[(spend, "three years", "initiator"), "p"]),
        (11, "Targets' spending grows faster than peacetime states' in the three years before", ramp.loc[(spend, "three years", "target"), "p"]),
        (13, "A late shift in the spending balance changes the initiator's odds", bm.loc[("military spending", 3, "all decided wars"), "p_shift"]),
        (13, "Side with the bigger ten-year spending stock wins", stock.loc[(0.1, "all decided wars"), "p_stock_alone"]),
        (13, "A recent surge relative to the stock changes the odds", stock.loc[(0.1, "all decided wars"), "p_recent_surge"]),
        (14, "First-year GDP growth of eventual winners below peacetime", wg.loc[("first year", "win"), "p_vs_peacetime"]),
        (14, "First-year GDP growth of eventual losers below peacetime", wg.loc[("first year", "lose"), "p_vs_peacetime"]),
        (14, "Winning side's GDP ahead of losing side's in the first year", gap.loc[("GDP", 1), "p"]),
        (14, "Winners' forces expand more than losers' by the fourth year (states)",
         mob.loc[("military personnel: index in fourth year", "states that fought four calendar years or more"), "p_states"]),
        (14, "Winners' forces expand more than losers' by the fourth year (wars)",
         mob.loc[("military personnel: index in fourth year", "states that fought four calendar years or more"), "p_wars"]),
        (15, "Initiators win less often against targets with a major power's defense pact",
         so.loc[("decided wars: who won", "target had a major power's defense pact"), "p"]),
        (15, "Pact partners' capability adds to the prediction", sm_.loc[("own, and what pact partners add", "what backers add to the ratio"), "p"]),
        (15, "Targets that won had more major-power support (1950-2012)",
         sp.loc["decided wars: target's support where the initiator won against where it lost", "p"]),
        (16, "States end a war below 90% of pre-war GDP more often than peacetime spans do", rd.loc[("GDP", "all"), "p_all_vs_peacetime"]),
        (16, "States end a war below 90% of pre-war military spending more often than peacetime spans do", rd.loc[(spend, "all"), "p_all_vs_peacetime"]),
        (16, "Losers end a war below pre-war military spending more often than winners", rd.loc[(spend, "losers"), "p_winners_vs_losers"]),
        (16, "Depleted winners regain pre-war military spending sooner than depleted losers", rt.loc[(spend, "winners"), "p_first_two_groups"]),
        (16, "Depleted winners regain pre-war GDP sooner than depleted losers", rt.loc[("GDP", "winners"), "p_first_two_groups"]),
    ]
    h = pd.DataFrame(tests, columns=["step", "test", "p"]).sort_values("p", kind="stable").reset_index(drop=True)
    n = len(h)
    adj = (h["p"] * n / (np.arange(n) + 1)).iloc[::-1].cummin().iloc[::-1].clip(upper=1)
    h["p_adjusted"], h["survives_at_0.05"] = adj, adj < 0.05
    h["p_any_dependence"] = (adj * (1 / (np.arange(n) + 1)).sum()).clip(upper=1)  # Benjamini-Yekutieli: holds however the tests depend on each other
    h.to_csv(ART / "headline_tests_adjusted.csv", index=False)
    print(h.round(4).to_string(index=False))
    print(f"\n{int(h['survives_at_0.05'].sum())} of {n} survive.")
    print("""
Caveats
- Coverage: one test per claim, chosen when the claim was written; the steps report many more.
- Coding: the correction controls the share of false discoveries among these tests, not the
  chance of any one error, and treats the tests as if they were not built on the same wars.
- Unobservable: a p-value says nothing about how the wars came to be in the record.""")


if __name__ == "__main__":
    main()
