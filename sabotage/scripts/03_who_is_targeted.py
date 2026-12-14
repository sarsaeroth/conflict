"""Sabotage step 03: which European states are targeted.

Two accounts of the campaign predict different targets. If operations punish support for
Ukraine, they should fall on the states that give most relative to their size. If they aim
at Europe's weight, they should follow the size of the economy, whatever the state gives.
Proximity is the third candidate: states bordering Russia or Belarus.

Unit: a European state in the Kiel tracker (31). Outcome: the number of Leiden events,
2022-2025, that name it (an event naming several states counts for each). Tested with rank
correlations and a Poisson count model with robust standard errors.

Reads data/processed/leiden_events.csv, leiden_event_countries.csv, aid_country_summary.csv,
data/raw/icct/aggregates.csv.
Writes artifacts/targeting_by_country.csv, targeting_tests.csv, fig_targeting.png.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC, ART = ROOT / "data" / "processed", ROOT / "artifacts"
BORDER = {"Finland", "Estonia", "Latvia", "Lithuania", "Poland", "Norway"}   # land border with Russia or Belarus


def main() -> None:
    ART.mkdir(exist_ok=True)
    ev = pd.read_csv(PROC / "leiden_events.csv")
    pc = pd.read_csv(PROC / "leiden_event_countries.csv").merge(ev[["event_id", "kinetic", "n_countries"]], on="event_id")
    c = pd.read_csv(PROC / "aid_country_summary.csv")
    c = c[(c["in_europe"] == 1) & ~c["donor"].str.startswith("EU (")].rename(columns={"donor": "country"}).copy()
    one = pc[pc["n_countries"] == 1]
    c["events"] = c["country"].map(pc["place"].value_counts()).fillna(0).astype(int)
    c["kinetic_events"] = c["country"].map(pc[pc["kinetic"]]["place"].value_counts()).fillna(0).astype(int)
    c["events_naming_it_alone"] = c["country"].map(one["place"].value_counts()).fillna(0).astype(int)
    c["border"] = c["country"].isin(BORDER).astype(int)
    c["log2_gdp"] = np.log2(c["gdp_2021_eur_bn"])
    icct = pd.read_csv(ROOT / "data" / "raw" / "icct" / "aggregates.csv", comment="#")
    c["icct_incidents"] = c["country"].map(icct[icct["dimension"] == "country"].set_index("category")["incidents"])
    cols = ["country", "events", "kinetic_events", "events_naming_it_alone", "icct_incidents", "gdp_2021_eur_bn",
            "military_alloc_pct_gdp", "total_alloc_pct_gdp", "border"]
    c.sort_values("events", ascending=False)[cols].to_csv(ART / "targeting_by_country.csv", index=False)

    rows = []
    for outcome in ("events", "kinetic_events", "events_naming_it_alone"):
        for x, label in (("gdp_2021_eur_bn", "size of economy"), ("military_alloc_pct_gdp", "military aid, % of GDP"),
                         ("total_alloc_pct_gdp", "all aid, % of GDP")):
            r, p = stats.spearmanr(c[outcome], c[x])
            rows.append({"outcome": outcome, "test": f"rank correlation with {label}", "n": len(c), "estimate": r, "p": p})
        u = stats.mannwhitneyu(c.loc[c["border"] == 1, outcome] / c.loc[c["border"] == 1, "gdp_2021_eur_bn"],
                               c.loc[c["border"] == 0, outcome] / c.loc[c["border"] == 0, "gdp_2021_eur_bn"])
        rows.append({"outcome": outcome, "test": "events per unit of GDP, border states against others (Mann-Whitney)", "n": len(c),
                     "estimate": (c.loc[c["border"] == 1, outcome].sum() / c.loc[c["border"] == 1, "gdp_2021_eur_bn"].sum())
                     / (c.loc[c["border"] == 0, outcome].sum() / c.loc[c["border"] == 0, "gdp_2021_eur_bn"].sum()), "p": u.pvalue})
        X = sm.add_constant(c[["log2_gdp", "military_alloc_pct_gdp", "border"]])
        m = sm.GLM(c[outcome], X, family=sm.families.Poisson()).fit(cov_type="HC1")
        for term, label in (("log2_gdp", "count model: rate ratio per doubling of GDP"),
                            ("military_alloc_pct_gdp", "count model: rate ratio per point of GDP given in military aid"),
                            ("border", "count model: rate ratio for a border state")):
            rows.append({"outcome": outcome, "test": label, "n": len(c), "estimate": np.exp(m.params[term]), "p": m.pvalues[term],
                         "ci_low": np.exp(m.conf_int().loc[term, 0]), "ci_high": np.exp(m.conf_int().loc[term, 1])})
    six = c[c["icct_incidents"].notna()]
    r, p = stats.spearmanr(six["events"], six["icct_incidents"])
    rows.append({"outcome": "events", "test": "rank correlation with ICCT's count, the six states ICCT reports", "n": len(six), "estimate": r, "p": p})
    t = pd.DataFrame(rows)
    t.to_csv(ART / "targeting_tests.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(c["gdp_2021_eur_bn"], c["events"], s=20 + 60 * c["military_alloc_pct_gdp"], c=np.where(c["border"] == 1, "#bc4749", "#2a6f97"), alpha=0.8)
    for r_ in c[(c["events"] >= 8) | (c["gdp_2021_eur_bn"] > 1000)].itertuples():
        ax.annotate(r_.country, (r_.gdp_2021_eur_bn, r_.events), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_ylim(0, 40)
    ax.set_xlabel("GDP in 2021, billion euros (log scale)")
    ax.set_ylabel("events naming the state, 2022-2025")
    ax.set_title("Targets follow the size of the economy and nearness to Russia\n(red: borders Russia or Belarus; larger dot: more military aid per unit of GDP)", fontsize=10)
    fig.savefig(ART / "fig_targeting.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(c.sort_values("events", ascending=False)[cols].head(14).round(2).to_string(index=False))
    print("\n", t.round(3).to_string(index=False))
    print("""
Caveats
- Coverage: 31 states and one researcher's list; a state with a large English- or
  Dutch-language press, active prosecutors or a government that attributes publicly will
  show more events for the same activity.
- Coding: an event naming several states counts for each; 2021 GDP stands in for size, and
  population or the size of the defence industry would rank states almost the same way.
  Aid is the whole-period total, so this cannot say which came first; step 04 takes timing.
- Unobservable: where Russia tried and failed unnoticed, and what it chose not to attempt.""")


if __name__ == "__main__":
    main()
