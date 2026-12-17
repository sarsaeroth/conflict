"""Drafting step 28: does foreign recruiting rise when recruiting at home gets dearer or yields less (design B), and how large is it (design D, conflict-zdj.5.18 and .5.13)?

Armenia has the only published list with enough dated contracts for a quarterly series. Tests use quarter-to-quarter changes, as step 18's trial advises for short series.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW, ART = ROOT / "data" / "raw", ROOT / "artifacts"
N_SIM = 4_000


def series() -> pd.DataFrame:
    m = pd.read_csv(RAW / "handcoded_foreigners/contracts_by_month.csv")
    m = m[m.month.ne("no date")]
    m["quarter"] = pd.PeriodIndex(m.month, freq="M").asfreq("Q").astype(str)
    b = pd.read_csv(ART / "russia_bonus_by_month.csv")
    b["quarter"] = pd.PeriodIndex(b.month, freq="M").asfreq("Q").astype(str)
    q = pd.DataFrame(index=pd.period_range("2022Q4", "2026Q3", freq="Q").astype(str))
    q["armenians"] = m[m.country.eq("Armenia")].groupby("quarter").contracts.sum()
    q["nine_other_countries"] = m[m.country.ne("Armenia")].groupby("quarter").contracts.sum()
    q["mean_regional_payment"] = b.groupby("quarter")["mean"].mean().round(0)
    q["home_contracts"] = pd.read_csv(RAW / "handcoded_signings/quarterly.csv").set_index("quarter").contracts
    return q.fillna({"armenians": 0, "nine_other_countries": 0})


def change_test(y: pd.Series, x: pd.Series, lag: int) -> tuple[float, float, float, float, int]:
    s = pd.DataFrame({"y": np.log(y).diff(), "x": np.log(x).diff().shift(lag)}).dropna()
    f = stats.linregress(s.x, s.y)
    half = stats.t.ppf(.975, len(s) - 2) * f.stderr
    return f.slope, f.slope - half, f.slope + half, f.pvalue, len(s)


def power(y: pd.Series, x: pd.Series, lag: int, slope: float) -> float:
    """Share of made-up series, with the seen scatter of changes and this slope, that the test picks up."""
    s = pd.DataFrame({"y": np.log(y).diff(), "x": np.log(x).diff().shift(lag)}).dropna()
    rng, sd = np.random.default_rng(2026), stats.linregress(s.x, s.y)
    e = (s.y - sd.intercept - sd.slope * s.x).std(ddof=2)
    return float(np.mean([stats.linregress(s.x, slope * s.x + rng.normal(0, e, len(s))).pvalue < .05 for _ in range(N_SIM)]))


def main() -> None:
    q = series()
    q.rename_axis("quarter").to_csv(ART / "home_and_abroad_by_quarter.csv")
    print(q.to_string())
    use, rows = q.loc["2023Q1":], []
    for claim, x, want in [("B1 foreigners rise with the payment at home", "mean_regional_payment", 1.0), ("B2 foreigners rise when signings at home fall", "home_contracts", -1.0)]:
        for lag in (0, 1):
            rows.append((claim, ["same quarter", "one quarter later"][lag], *change_test(use.armenians, use[x], lag), want, power(use.armenians, use[x], lag, want)))
    r = pd.DataFrame(rows, columns=["claim", "timing", "slope", "low", "high", "p", "changes", "effect_expected", "power_for_it"])
    r.round(4).to_csv(ART / "substitution_tests.csv", index=False)
    print(r.round(3).to_string(index=False))

    h = pd.read_csv(ART / "russia_home_and_abroad.csv").set_index("year")
    pop = 146.1e6  # Russia's population as Rosstat counts it, 2025
    foreign, home = h.foreigners_identified[2025], (h.contracts_low[2025], h.contracts_high[2025])
    like = [foreign / (c / pop) / 1e6 for c in home]
    scale = [("foreigners identified as signing in 2025", foreign), ("contracts at home in 2025, low", home[0]), ("contracts at home in 2025, high", home[1]),
             ("population of a Russian region yielding as many, millions, low", min(like)), ("the same, high", max(like)),
             ("foreigners identified, 2022 to September 2026", 45959), ("North Koreans sent by their state (FIDH report, about)", 14000)]
    pd.DataFrame(scale, columns=["measure", "value"]).round(1).to_csv(ART / "foreign_scale.csv", index=False)
    print(pd.DataFrame(scale).to_string(index=False, header=False))

    f = pd.read_csv(RAW / "handcoded_foreigners/figures.csv", dtype={"from": str, "to": str, "as_of": str})
    f = f[f.iso3.notna() & f.measure.eq("signed") & f["from"].isna()]
    ours = f[f.who.eq("Ukraine project")].sort_values("as_of").groupby("iso3").number.last()
    gov = f[f.who.eq("home government")].sort_values("as_of").groupby("iso3").agg(home_government=("number", "last"), counted=("as_of", "last"))
    g = gov.join(ours.rename("ukraine_project"), how="inner")
    g["project_per_100_of_government"] = (100 * g.ukraine_project / g.home_government).round(0)
    g.to_csv(ART / "foreign_counts_compared.csv")
    print(g)


if __name__ == "__main__":
    main()
