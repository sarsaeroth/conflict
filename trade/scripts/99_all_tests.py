"""Trade step 99: one test per claim, corrected together (Benjamini-Hochberg).

Collects the headline test for each claim from steps 01 and 03-09 and reports which
survive a 5% false-discovery rate. A new headline test goes here; it is numbered 99 so
that it runs after every analysis step. Writes artifacts/headline_tests_adjusted.csv.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ART = Path(__file__).resolve().parents[1] / "artifacts"


def pick(name: str, where: dict, col: str) -> float:
    t = pd.read_csv(ART / name)
    for k, v in where.items():
        t = t[t[k] == v]
    assert len(t) == 1, (name, where, len(t))
    return float(t[col].iloc[0])


def grt_p(variable: str, table_start: str) -> float:
    t = pd.read_csv(ART / "grt_replication.csv")
    t = t[(t["variable"] == variable) & t["table"].str.startswith(table_start)]
    assert len(t) == 1, (variable, len(t))
    return float(2 * stats.norm.sf(abs(t["coef"].iloc[0] / t["se"].iloc[0])))


def main() -> None:
    P, B, HS, HT, X = "presence_tests.csv", "bri_stacked_tests.csv", "huawei_stance_tests.csv", "huawei_timing_tests.csv", "xinjiang_tests.csv"
    al = {"sample": "all countries"}
    w7 = "1995-2025 only (joiners of the WTO era)"
    j = {"sample": "all joiners 1996-2020"}
    xs = {"model": "OLS score, with prior voting"}
    rows = [
        ("WTO", "GATT/WTO participants traded more with each other, 1946-2004 (replication)", grt_p("gattPP", "Table 2 col 2")),
        ("WTO", "they still did in the Uruguay period, 1995-2004 (replication)", grt_p("gattPP_round8", "Table 4")),
        ("WTO", "pairs that became joint members trade more, within 1995-2025", pick("wto_extension_tests.csv", {"model": w7, "predictor": "both_in"}, "p")),
        ("WTO", "trade in the years before accession differed from the year before (lead-up)", pick("wto_joining_tests.csv", j, "lead_up_joint_p")),
        ("WTO", "trade is higher in the first five years after accession", pick("wto_joining_tests.csv", j, "years_0_to_4_p")),
        ("WTO", "trade is higher five to ten years after accession", pick("wto_joining_tests.csv", j, "years_5_to_10_p")),
        ("presence", "Chinese finance is followed by a higher Chinese share of trade", pick(P, {**al, "test": "1 finance then China's trade share"}, "p")),
        ("presence", "Chinese finance is followed by a lower US share of trade", pick(P, {**al, "test": "2 finance then the US trade share"}, "p")),
        ("presence", "Chinese finance is followed by UN votes moving toward China", pick(P, {**al, "test": "3 finance and trade then voting lean toward China", "predictor": "fin_past"}, "p")),
        ("presence", "a rising Chinese trade share is followed by UN votes moving toward China", pick(P, {**al, "test": "3 finance and trade then voting lean toward China", "predictor": "d_trade_share_china_past"}, "p")),
        ("presence", "voting with China is followed by more Chinese finance", pick(P, {**al, "test": "4 voting lean then later finance (direction check)"}, "p")),
        ("Belt and Road", "after joining, China's share of imports rises (stacked)", pick(B, {"outcome": "import_share_china", "joining_years": "all"}, "p")),
        ("Belt and Road", "after joining, the US share of trade falls (stacked)", pick(B, {"outcome": "trade_share_us", "joining_years": "all"}, "p")),
        ("Belt and Road", "after joining, Chinese finance changes (stacked)", pick(B, {"outcome": "china_finance_gdp", "joining_years": "all"}, "p")),
        ("Belt and Road", "after joining, UN votes move toward China (stacked)", pick(B, {"outcome": "lean_china", "joining_years": "all"}, "p")),
        ("Belt and Road", "UN voting lean differed in the years before joining from the year before (lead-up)", pick("bri_event_tests.csv", {"outcome": "lean_china", **al}, "lead_up_p")),
        ("Huawei", "stance in 2021 follows UN voting distance from the US", pick(HS, {"model": "OLS, stance 1-4", "predictor": "vote_distance_us"}, "p")),
        ("Huawei", "stance in 2021 follows a US security tie", pick(HS, {"model": "OLS, stance 1-4", "predictor": "us_pact_core"}, "p")),
        ("Huawei", "stance in 2021 follows China's share of trade", pick(HS, {"model": "OLS, stance 1-4", "predictor": "trade_share_china"}, "p")),
        ("Huawei", "states voting further from the US restrict later or never", pick(HT, {"model": "all states", "predictor": "vote_distance_us"}, "p")),
        ("Huawei", "states with a US security tie restrict sooner", pick(HT, {"model": "all states", "predictor": "us_pact_core"}, "p")),
        ("Huawei", "states trading more with China restrict later", pick(HT, {"model": "all states", "predictor": "trade_share_china"}, "p")),
        ("Huawei", "richer states restrict sooner", pick(HT, {"model": "all states", "predictor": "log_gdp_pc"}, "p")),
        ("Huawei", "among US-tied states, China's share of trade changes the timing", pick(HT, {"model": "states with a US tie only", "predictor": "trade_share_china"}, "p")),
        ("Xinjiang", "states with more Chinese finance sided with China", pick(X, {**xs, "predictor": "china_finance_stock"}, "p")),
        ("Xinjiang", "states trading more with China sided with China", pick(X, {**xs, "predictor": "trade_share_china"}, "p")),
        ("Xinjiang", "states already voting with China sided with China", pick(X, {**xs, "predictor": "lean_china"}, "p")),
        ("Xinjiang", "richer states sided against China", pick(X, {**xs, "predictor": "log_gdp_pc"}, "p")),
    ]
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
- Coverage: the tests share a few country panels, so they are not independent.
- Coding: one test was chosen per claim by hand; the alternatives are in each step's output.
  A claim is listed in the direction it was hypothesised; a small p-value can belong to an
  effect in the opposite direction (see the step's output for the sign).
- Unobservable: the correction guards against chance findings, not against confounding.""")


if __name__ == "__main__":
    main()
