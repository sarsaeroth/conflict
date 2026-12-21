"""Drafting step 99: one test per claim, corrected together (Benjamini-Hochberg). Where a claim has several nulls, the largest p counts."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

ART = Path(__file__).resolve().parents[1] / "artifacts"


def main() -> None:
    rows = []
    r = pd.read_csv(ART / "recruit_tests.csv")
    for c in r[r.outcome.eq("fighters") & ~r.claim.str.contains("added after")].itertuples():
        rows.append((f"foreign fighters: {c.claim}", c.b, max(x for x in (c.p_cluster, c.p_flip, c.p_swap) if pd.notna(x))))
    for c in pd.read_csv(ART / "company_tests.csv").itertuples():
        if "without the United States" not in c.claim:
            rows.append((f"companies, {c.claim}", c.b, max(x for x in (c.p_cluster, c.p_flip, c.p_swap) if pd.notna(x))))
    for c in pd.read_csv(ART / "wagner_tests.csv").itertuples():
        rows.append((f"Wagner, {c.test}", c.hosts - c.others, c.p))
    n = pd.read_csv(ART / "neighbourhood_tests.csv")
    # Holding the neighbourhood fixed re-tests the democracy claim: it enters once, with its largest p. Extra rows would loosen the correction for the rest
    again = n[n.kind.isin(["A1", "A2"])]
    rows = [(c, b, max(p, again[["p_cluster", "p_flip"]].max(axis=None))) if c == "foreign fighters: democracy" else (c, b, p) for c, b, p in rows]
    t = n[n.kind.eq("A3")].iloc[0]
    rows.append((f"foreign fighters: {t.claim}", t.b, max(t.p_cluster, t.p_flip)))
    k = pd.read_csv(ART / "neighbourhood_break.csv").iloc[0]
    rows.append((f"foreign fighters: {k.what}", k.z_or_b, k.p))
    t = pd.DataFrame(rows, columns=["claim", "effect", "p"])
    t["p_adjusted"] = multipletests(t.p, method="fdr_bh")[1]
    t["p_any_dependence"] = multipletests(t.p, method="fdr_by")[1]  # Benjamini-Yekutieli: holds however the tests depend on each other
    t["survives"] = t.p_adjusted < .05
    t.sort_values("p").round(4).to_csv(ART / "headline_tests_adjusted.csv", index=False)
    print(t.sort_values("p").round(4).to_string(index=False))

    # Who dies inside Russia is a separate question with its own design, so its claims are corrected among themselves
    r = pd.read_csv(ART / "russia_tests.csv")
    names = {"poor": "poverty", "nonrus": "share not ethnic Russian"}
    what = {"all phases": "deaths per man, whole war", "change, phase 4 against phase 1": "change from 2022 to 2024-25", "coverage: log documented over excess": "share of deaths documented"}
    rows = [(f"{what[c.model]}: {names[c.share]}", c.b, c.p) for c in r[r.model.isin(what)].itertuples()]
    k = pd.read_csv(ART / "russia_capitals.csv").iloc[0]
    rows.append(("deaths per man, whole war: Moscow and St Petersburg below prediction", k.log_gap, k.p))
    b = pd.read_csv(ART / "russia_bonus_tests.csv").set_index(["test", "term"])
    for label, at, col in (("bonuses: own payment and later deaths of volunteers", ("B2 own payment", "months 2-7 before"), "p_permutation"),
                           ("bonuses: best payment nearby and deaths of volunteers", ("B3 with neighbours", "best within 1,000 km"), "p_clustered"),
                           ("bonuses: payments raised after deaths", ("B4 with later payments", "months 1-6 after"), "p_clustered")):
        rows.append((label, b.loc[at, "elasticity"], b.loc[at, col]))
    w = pd.read_csv(ART / "russia_bonus_who_pays.csv").set_index("term")
    rows.append(("bonuses: poorer regions pay a different sum", w.log_payment.iloc[0], w.p_permutation.iloc[0]))
    a = pd.read_csv(ART / "russia_age_tests.csv").set_index("test")
    for label, at in (("age: volunteers killed got older, years per year", "A1 volunteers"), ("age: volunteers against mobilised men, years per year", "A2 volunteers minus mobilised")):
        rows.append((label, a.change_per_year[at], a.p[at]))
    t = pd.DataFrame(rows, columns=["claim", "effect", "p"])
    t["p_adjusted"] = multipletests(t.p, method="fdr_bh")[1]
    t["p_any_dependence"] = multipletests(t.p, method="fdr_by")[1]  # Benjamini-Yekutieli: holds however the tests depend on each other
    t["survives"] = t.p_adjusted < .05
    t.sort_values("p").round(4).to_csv(ART / "headline_tests_russia.csv", index=False)
    print(t.sort_values("p").round(4).to_string(index=False))

    # Foreigners in place of one's own citizens (design in conflict-zdj.5.18): seven claims, corrected among themselves
    f = pd.read_csv(ART / "draft_or_foreigners_tests.csv")
    rows = [(c.claim, c.b, c.p_worse) for c in f.itertuples()]
    b = pd.read_csv(ART / "substitution_tests.csv").query("timing == 'same quarter'")
    rows += [(c.claim, c.slope, c.p) for c in b.itertuples()]
    c = pd.read_csv(ART / "stop_list_tests.csv").iloc[0]
    rows.append(("C listed countries move up a size range less often (countries fewer than expected)", c.listed_moved_up - c.expected_if_list_made_no_difference, c.p))
    t = pd.DataFrame(rows, columns=["claim", "effect", "p"])
    t["p_adjusted"] = multipletests(t.p, method="fdr_bh")[1]
    t["p_any_dependence"] = multipletests(t.p, method="fdr_by")[1]  # Benjamini-Yekutieli: holds however the tests depend on each other
    t["survives"] = t.p_adjusted < .05
    t.sort_values("p").round(4).to_csv(ART / "headline_tests_substitution.csv", index=False)
    print(t.sort_values("p").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
