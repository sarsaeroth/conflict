"""Markets step 99: one test per claim, corrected together (Benjamini-Hochberg).

Collects the headline test for each claim from steps 05 to 27 and reports which survive a 5% false-discovery rate.
A new headline test goes here; it is numbered 99 so that it runs after every analysis step. Where a step
reports an interval and no p-value (step 05), p comes from the interval by the normal approximation.
Claims marked 'chosen after a first look' were not planned; for them even a corrected p-value is too kind.
Writes artifacts/headline_tests_adjusted.csv.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ART = Path(__file__).resolve().parents[1] / "artifacts"


def row(name: str, where: dict) -> pd.Series:
    t = pd.read_csv(ART / name)
    for k, v in where.items():
        t = t[t[k] == v]
    assert len(t) == 1, (name, where, len(t))
    return t.iloc[0]


def main() -> None:
    OV, GJ, SQ, LE, TR, HY, TI, LW, IR, LL = ("overpricing_tests.csv", "gjp_market_against_poll.csv", "same_question_tests.csv", "learning_tests.csv", "same_traders_tests.csv", "hype_tests.csv",
                                              "hype_timing.csv", "long_war_tests.csv", "iran_correlations.csv", "iran_lead_lag.csv")
    BO = "bond_tests_27.csv"
    p = lambda name, where, col="p": float(row(name, where)[col])
    test = lambda name, label: p(name, {"test": label})
    week = {"at": "a week after opening"}
    c = row("calibration_scores.csv", {"priced": "a week after opening", "contracts_of": "all conflict contracts"})
    gain_p = float(2 * stats.norm.sf(c["market_gain"] / ((c["gain_ci_high"] - c["gain_ci_low"]) / 3.92)))
    main_pair = {"sample": "one day after both open (main)"}
    strikes, truce = "prediction exchange: strike and ground-operation contracts", "prediction exchange: truce contracts"
    late = "chosen after a first look: "
    rows = [
        ("accuracy", "Polymarket's conflict prices forecast better than a base rate", gain_p),
        ("accuracy", "Polymarket: 'yes' is mispriced on average", p(OV, {"venue": "Polymarket", "test": "all prices"})),
        ("accuracy", "Polymarket: events priced at 50% or more are overpriced", p(OV, {"venue": "Polymarket", "test": "priced 50% or more"})),
        ("accuracy", "Manifold: 'yes' is overpriced on conflict", p(OV, {"venue": "Manifold", "test": "all prices"})),
        ("accuracy", "Good Judgment markets: 'yes' is overpriced, all subjects", p(OV, {"venue": "Good Judgment Project, all subjects", "test": "all prices"})),
        ("markets and polls", "a market beats the plain average of a poll, all subjects", p(GJ, {**week, "questions_about": "all questions", "first": "market", "second": "poll"})),
        ("markets and polls", "a market differs from a sharpened poll, all subjects", p(GJ, {**week, "questions_about": "all questions", "first": "market", "second": "sharpened poll"})),
        ("markets and polls", "superforecasters beat a market, all subjects", p(GJ, {**week, "questions_about": "all questions", "first": "superforecaster poll", "second": "market"})),
        ("markets and polls", "a market beats a base rate on conflict, 2012-2015", p(GJ, {**week, "questions_about": "conflict", "first": "market", "second": "base rate"})),
        ("money", "Manifold and Polymarket price the same question differently", p(SQ, main_pair, "p_gap_event")),
        ("money", "one of them is more accurate on the same question", p(SQ, main_pair, "p_brier_event")),
        ("trend", "overpricing shrank from 2022 to 2026, both sites", test(LE, "1 yearly trend, all questions")),
        ("violence", "escalation and calm questions moved apart", test(LE, "1 difference between the two trends")),
        ("violence", "a rise in real events goes with escalation being underpriced", test(LE, "2 effect of a change in real events, escalation questions")),
        ("traders", "new people explain Manifold's trend", test(TR, "3 difference: traders coming and going")),
        ("traders", "one person does better with experience", test(TR, "added: one person's progress, ten times more questions: gain per share")),
        ("traders", late + "experienced traders earn more than new ones on the same question", test(TR, "added: same question, experienced minus new: gain per share")),
        ("questions", "the kind of question, all parts together, explains Manifold's trend", test(TR, "added: trend removed by the kind of question")),
        ("questions", late + "which war is asked about explains Manifold's trend", test(TR, "added: Manifold, yearly trend removed by theatre")),
        ("questions", late + "Polymarket's trend holds inside each war", test(TR, "added: Polymarket, yearly trend inside each theatre")),
        ("news", "more coverage goes with more overpricing", test(HY, "1 both sites: coverage")),
        ("news", "more public attention goes with more overpricing", test(HY, "1 both sites: attention")),
        ("news", "coverage of a question's own kind matters more than the other kind", test(HY, "2 both sites: own minus other")),
        ("news", "coverage and prices move on the same day", p(TI, {"sample": "both sites", "days_coverage_after_price": 0}, "p_all_lags")),
        ("news", "coverage moves the day before prices", p(TI, {"sample": "both sites", "days_coverage_after_price": -1}, "p_all_lags")),
        ("news", "coverage explains the gap between Iran and Ukraine and Gaza", test(HY, "4 Manifold, Iran minus Ukraine and Gaza: error predicted from coverage")),
        ("war length", "long wars are overpriced more than the rest", test(LW, "1 both sites: long wars minus the rest")),
        ("war length", "the same war is overpriced more once it is long", test(LW, "2 both sites: the same theatre, long minus before")),
        ("war length", "questions where 'yes' means no change are underpriced", test(LW, "4 continuity questions: came true minus price")),
        ("bonds and winners", "the side with the lower bond yield before a war wins", test(BO, "1 lower yield before the war wins, all 27 wars")),
        ("bonds and winners", "the side whose bonds do better at the outbreak wins", test(BO, "2 better bonds at the outbreak wins, all 27 wars")),
        ("bonds and winners", "the winner's lead in bond prices grows during the war", test(BO, "3 growth of the winner's lead from the outbreak to the last months, all 27 wars")),
        ("bonds and winners", "losers' bonds have fallen further than winners' by the last months", test(BO, "4 winners minus losers against neutral countries, last months of the war, all wars")),
        ("Iran 2026", "strike contracts move with the street dollar in Tehran", p(IR, {"series_a": strikes, "series_b": "street dollar in Tehran"}, "p_rotation")),
        ("Iran 2026", "truce contracts move against the street dollar in Tehran", p(IR, {"series_a": truce, "series_b": "street dollar in Tehran"}, "p_rotation")),
        ("Iran 2026", "strike contracts move a day before the street dollar", p(LL, {"yesterday": strikes, "today": "street dollar in Tehran"}, "p_rotation")),
    ]
    t = pd.DataFrame(rows, columns=["group", "claim", "p"])
    t["p_adjusted"] = multipletests(t["p"], method="fdr_bh")[1]
    t["p_any_dependence"] = multipletests(t["p"], method="fdr_by")[1]  # Benjamini-Yekutieli: holds however the tests depend on each other
    t["survives_5pct"] = t["p_adjusted"] < 0.05
    t = t.sort_values("p", kind="stable").reset_index(drop=True)
    t.to_csv(ART / "headline_tests_adjusted.csv", index=False)
    pd.set_option("display.width", 200, "display.max_colwidth", 100)
    print(t.round(4).to_string(index=False))
    print(f"\n{int(t['survives_5pct'].sum())} of {len(t)} headline tests survive; {int((t['p'] < 0.05).sum())} are below 0.05 before correction.")
    print("""
Caveats
- Coverage: most tests share the same questions on the same few wars, so they are far from independent.
- Coding: one test was chosen per claim by hand; the alternatives are in each step's output. A small p-value can belong to an effect in the
  opposite direction (see the step's output for the sign).
- Unobservable: the correction guards against chance findings, not against confounding or against ideas tried and dropped along the way.""")


if __name__ == "__main__":
    main()
