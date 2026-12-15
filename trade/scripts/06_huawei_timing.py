"""Trade step 06: how soon does a state restrict Huawei, and what speeds it up?

Outcome: the date of a state's first restriction on Huawei or ZTE in its public networks,
from our own compilation (data/raw/handcoded_huawei/country_status.csv, derived from the
dated, sourced rows of decisions.csv; operator choices, US pledges, proposals and rules for
government networks alone do not count). Clock: months from January 2018 (the first ban
was Australia's, August 2018) to the first restriction, or to December 2026 if none.

Risk set: every state in the step 02 panel with 2017 values. A state with no restriction
on record is treated as not having restricted; a missed restriction in a little-covered
state would be coded as none (see caveats).

Predictors (2017): US security tie (hand list, as step 04), UN voting distance from the
United States, China's share of the state's trade, log GDP per head.

A stricter reading is run as well: six states whose only restriction is a law giving the
government the power to exclude a supplier, with no supplier designated as far as public
sources show (Spain, Poland, Austria, Ireland, Slovakia, Albania), are counted as not
having restricted.

Tests: Cox proportional-hazards model (hazard ratios), and the share restricting by the
end of 2019, 2021, 2023 and 2026 in the four groups of tie by high or low China trade.

Writes artifacts/huawei_timing_tests.csv, huawei_timing_groups.csv.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "artifacts"
PRED = ["us_pact_core", "vote_distance_us", "trade_share_china", "log_gdp_pc"]
END = pd.Timestamp("2026-12-01")
START = pd.Timestamp("2018-01-01")
POWER_UNUSED = {"ESP", "POL", "AUT", "IRL", "SVK", "ALB"}       # from the second-pass notes in data/raw/handcoded_huawei/coder_notes.txt


def build() -> pd.DataFrame:
    step04 = importlib.import_module("04_who_restricts_huawei")
    p = pd.read_csv(PROC / "influence_panel.csv")
    p = p[p["year"] == 2017][["iso3", "region", "vote_distance_us", "trade_share_china", "gdp_usd"]]
    pop = pd.read_csv(next((RAW / "wdi" / "SP.POP.TOTL").glob("API_*.csv")), skiprows=4)[["Country Code", "2017"]].rename(columns={"Country Code": "iso3", "2017": "pop"})
    s = pd.read_csv(RAW / "handcoded_huawei" / "country_status.csv")[["iso3", "first_restriction_date", "status_end_2021"]]
    d = p.merge(pop, on="iso3", how="left").merge(s, on="iso3", how="left")
    d["log_gdp_pc"] = np.log(d["gdp_usd"] / d["pop"])
    d["us_pact_core"] = d["iso3"].isin(step04.US_TIE).astype(int)
    d["in_compilation"] = d["status_end_2021"].notna().astype(int)
    raw = d["first_restriction_date"].astype("string")
    padded = raw.where(raw.str.len() != 4, raw + "-07-01").where(raw.str.len() != 7, raw + "-15")   # year only -> mid-year; month only -> mid-month
    padded = padded.where(raw.str.len() != 4, raw + "-07-01")
    first = pd.to_datetime(padded, format="%Y-%m-%d", errors="raise")
    d["restricted"] = first.notna().astype(int)
    d["months"] = ((first.fillna(END) - START).dt.days / 30.44).clip(lower=0.5)
    d["first"] = first
    return d.dropna(subset=PRED).sort_values("iso3").reset_index(drop=True)


def cox(m: pd.DataFrame, label: str, pred: list[str] = PRED) -> list[dict]:
    Z = (m[pred] - m[pred].mean()) / m[pred].std()
    if "us_pact_core" in pred:
        Z["us_pact_core"] = m["us_pact_core"]
    r = sm.PHReg(m["months"], Z, status=m["restricted"], ties="efron").fit(method="bfgs", maxiter=1000, disp=0)   # the default Newton step fails on this sample
    ci = r.conf_int()
    return [{"model": label, "predictor": x, "hazard_ratio": np.exp(r.params[j]), "ci_low": np.exp(ci[j][0]), "ci_high": np.exp(ci[j][1]), "p": r.pvalues[j],
             "states": len(m), "restricted": int(m["restricted"].sum())} for j, x in enumerate(pred)]


def main() -> None:
    d = build()
    rows = (cox(d, "all states") + cox(d[d["in_compilation"] == 1], "states in the compilation only")
            + cox(d[d["us_pact_core"] == 1], "states with a US tie only", PRED[1:]))
    strict = d.copy()
    unused = strict["iso3"].isin(POWER_UNUSED)
    strict.loc[unused, "restricted"] = 0
    strict.loc[unused, "months"] = ((END - START).days / 30.44)
    rows += cox(strict, "all states, strict reading (unused powers do not count)")
    t = pd.DataFrame(rows)
    t.to_csv(ART / "huawei_timing_tests.csv", index=False)
    print(t.round(3).to_string(index=False))
    d["china_trade_high"] = (d["trade_share_china"] > d["trade_share_china"].median()).astype(int)
    g = []
    for (tie, hi), x in d.groupby(["us_pact_core", "china_trade_high"]):
        row = {"us_tie": tie, "china_trade_high": hi, "states": len(x)}
        for y in (2019, 2021, 2023, 2026):
            row[f"restricted_by_end_{y}"] = (x["first"] <= pd.Timestamp(f"{y}-12-31")).mean()
        row["median_months_to_restriction_if_any"] = x.loc[x["restricted"] == 1, "months"].median()
        g.append(row)
    g = pd.DataFrame(g)
    g.to_csv(ART / "huawei_timing_groups.csv", index=False)
    print("\n" + g.round(2).to_string(index=False))
    print("\nTied states with no restriction on record:", ", ".join(sorted(d[(d.us_pact_core == 1) & (d.restricted == 0)]["iso3"])))
    print("""
Caveats
- Coverage: our own compilation, 104 states; the 2023-2026 search was thinner than the
  rest, and several states were not reached (Croatia, Malta, Pakistan, Morocco among them).
  A state outside the compilation is counted as not having restricted.
- Coding: 'restriction' includes laws that allow a supplier to be excluded even where none
  has been (Spain, Austria, Ireland), and a few bills and drafts; 265 of 285 rows rest on
  one reader. The security tie is a hand list for 2017.
- Unobservable: private pressure, intelligence sharing, and the installed base of Chinese
  equipment. Tie, voting distance and income are correlated.""")


if __name__ == "__main__":
    main()
