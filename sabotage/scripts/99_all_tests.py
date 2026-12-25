"""Sabotage step 99: one test per claim, corrected together (Benjamini-Hochberg).

Collects the headline test for each claim made in the notebook from steps 03, 04, 07, 08,
12, 15 and 19 and reports which survive a 5% false-discovery rate. A new headline test goes here; it is numbered 99
so that it runs after every analysis step.
Writes artifacts/headline_tests_adjusted.csv.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

ART = Path(__file__).resolve().parents[1] / "artifacts"


def pick(name: str, where: dict, col: str) -> float:
    t = pd.read_csv(ART / name)
    for k, v in where.items():
        t = t[t[k] == v]
    assert len(t) == 1, (name, where, len(t))
    return float(t[col].iloc[0])


def main() -> None:
    cd = {"set": "clean discrete"}
    rows = [
        ("targeting", "larger economies see more operations (count model)", pick("targeting_tests.csv", {"outcome": "events", "test": "count model: rate ratio per doubling of GDP"}, "p")),
        ("targeting", "border states see more operations (count model)", pick("targeting_tests.csv", {"outcome": "events", "test": "count model: rate ratio for a border state"}, "p")),
        ("targeting", "states giving more military aid see more operations (count model)", pick("targeting_tests.csv", {"outcome": "events", "test": "count model: rate ratio per point of GDP given in military aid"}, "p")),
        ("signal", "operations follow aid announcements, by month", pick("after_aid_tests.csv", {"outcome": "all single-month events", "exposure": "military aid announced in the three months before"}, "p_model")),
        ("signal", "acts follow aid announcements, by day (30 days)", pick("lens_trigger_daily.csv", {"set": "in scope, clean, dated", "trigger": "military aid", "window_days": 30}, "p_two_sided")),
        ("answer", "border states name Russia more often", pick("answered_tests.csv", {**cd, "group": "border state", "answer": "official naming Russia"}, "p_fisher")),
        ("answer", "destructive acts are named more often", pick("answered_tests.csv", {**cd, "group": "destructive act", "answer": "official naming Russia"}, "p_fisher")),
        ("answer", "kind of act changes whether arrests follow", pick("lens_response_by_tier.csv", {"answer": "arrests"}, "p_permutation")),
        ("answer", "kind of act changes whether Russia is named", pick("lens_response_by_tier.csv", {"answer": "named_russia"}, "p_permutation")),
        ("answer", "kind of act changes whether a step is aimed at Russia", pick("lens_response_by_tier.csv", {"answer": "outward_response"}, "p_permutation")),
        ("answer", "border states name Russia sooner after the public report", float(pd.read_csv(ART / "lens_naming_delay.csv")["p_border_v_other_mann_whitney"].iloc[0])),
        ("quiet", "fewer acts follow an arrest within 30 days", pick("quiet_tests.csv", {**cd, "answer": "arrest within 30 days"}, "p_within_country_year")),
        ("quiet", "fewer acts follow an official naming within 30 days", pick("quiet_tests.csv", {**cd, "answer": "official naming Russia within 30 days"}, "p_within_country_year")),
    ]
    e = pd.read_csv(ART / "lens_escalation.csv")["row"]
    for col, claim in (("violent_or_destructive", "acts became more violent or destructive (2024-25 v 2022-23)"), ("heavy_damage", "acts did more damage (2024-25 v 2022-23)")):
        line = e[e.str.startswith(f"trend in {col}")].iloc[0]
        rows.append(("escalation", claim, float(line.split("Fisher p=")[1].rstrip(")"))))
    c = pd.read_csv(ART / "china_trigger_tests.csv")
    c = c[((c["series"] == "taiwan_aircraft") & (c["era"] == "all aircraft detected")) | (c["series"] == "senkaku_contiguous")]
    for _, r in c.iterrows():       # one series per target, fixed in advance: all aircraft around Taiwan, vessels in the Senkakus' contiguous zone
        where = "aircraft around Taiwan" if r["series"] == "taiwan_aircraft" else "vessels near the Senkakus"
        rows.append(("china signal", f"more Chinese {where} after: {r['trigger']}", float(r["p_rise"])))
    for test, claim in (       # step 15: eight senders, provisional lists
            ("answered: means not used (D) against violence or destruction (A, B)", "preparatory acts are answered less often than violent or destructive ones"),
            ("arrests: means not used (D) against violence or destruction (A, B)", "preparatory acts bring arrests more often"),
            ("arrests: interference (C) against violence or destruction (A, B)", "interference brings arrests less often"),
            ("answered: interference (C) against violence or destruction (A, B)", "interference is answered more often"),
            ("named: democratic against autocratic target", "democratic targets name the sender more often"),
            ("answered: democratic against autocratic target", "democratic targets answer more often"),
            ("played down: democratic against autocratic target", "autocratic targets play acts down more often"),
            ("named within a week (of those named with dates): democratic against autocratic target", "democratic targets are slower to name the sender"),
            ("answered: inside an armed conflict against outside one", "acts inside an armed conflict are answered more often"),
            ("played down: inside an armed conflict against outside one", "acts inside an armed conflict are played down less often"),
            ("answered: do senders differ, among acts of the same tier", "senders differ in how often they are answered, for the same kind of act")):
        rows.append(("across senders", claim, pick("across_senders_tests.csv", {"test": test}, "p")))
    for h, claim in (("H1", "autocratic senders commit more violent acts"), ("H2", "democratic senders' acts are officially attributed less often"),      # step 19: twelve senders
                     ("H3", "democratic senders' acts bring arrests less often"), ("H4", "democratic senders later admit more of their acts")):
        rows.append(("sender's regime", claim, pick("regime_tests.csv", {"hypothesis": h}, "p")))
    t = pd.DataFrame(rows, columns=["group", "claim", "p"])
    t["p_adjusted"] = multipletests(t["p"], method="fdr_bh")[1]
    t["p_any_dependence"] = multipletests(t["p"], method="fdr_by")[1]  # Benjamini-Yekutieli: holds however the tests depend on each other
    t["survives_5pct"] = t["p_adjusted"] < 0.05
    t = t.sort_values("p", kind="stable").reset_index(drop=True)
    t.to_csv(ART / "headline_tests_adjusted.csv", index=False)
    print(t.round(4).to_string(index=False))
    print(f"\n{int(t['survives_5pct'].sum())} of {len(t)} headline tests survive; {int((t['p'] < 0.05).sum())} are below 0.05 before correction.")
    print("""
Caveats
- Coverage: the tests share one small list of events, so they are not independent.
- Coding: one test was chosen per claim by hand; the alternatives are in each step's output.
- Unobservable: the correction guards against chance findings, not against a biased list.""")


if __name__ == "__main__":
    main()
