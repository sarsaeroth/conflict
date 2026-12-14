"""Kostyuk and Gartzke's own argument, by kind of operation.

Their claim: as a country's Internet access grows it takes part in more cyber conflict,
espionage above all, and in less conventional conflict ("indirect substitution").
They test it on DCID 1.5 and dispute-level MID data, 2000-2010. This script asks the
same thing of this project's data: directed dyad-years from script 17, with the log of
Internet users as a share of population (World Bank, IT.NET.USER.ZS) for the attacker and
the target, standardized, plus last year's outcome. Standard errors clustered by dyad.

Not a replication: only dyads with a DCID incident are included, where they use all
rivalries, and there are no other covariates. Taiwan is not in the World Bank series and
its dyad-years are dropped.

Reads data/raw/worldbank/internet_users_pct.csv.
Writes artifacts/internet_access_models.csv.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
kg = importlib.import_module("17_kg_comparison")
ov = importlib.import_module("19_overlap_reply_window")

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
ISO3 = {"AF": "AFG", "AU": "AUS", "BH": "BHR", "CA": "CAN", "CN": "CHN", "EE": "EST", "FR": "FRA", "GE": "GEO",
        "DE": "DEU", "IN": "IND", "IR": "IRN", "IQ": "IRQ", "IL": "ISR", "JP": "JPN", "LB": "LBN", "LT": "LTU",
        "KP": "PRK", "PK": "PAK", "PH": "PHL", "PL": "POL", "RU": "RUS", "KR": "KOR", "SA": "SAU", "SG": "SGP",
        "SY": "SYR", "TR": "TUR", "GB": "GBR", "US": "USA", "UA": "UKR", "VN": "VNM"}
FLOOR = 0.01  # percent; North Korea is recorded as zero


def internet() -> pd.DataFrame:
    w = pd.read_csv(ROOT / "data" / "raw" / "worldbank" / "internet_users_pct.csv", skiprows=4)
    w = w.melt(id_vars=["Country Code"], value_vars=[str(y) for y in range(2000, 2015)], var_name="year", value_name="pct")
    w["year"] = w["year"].astype(int)
    w = w.sort_values(["Country Code", "year"])
    w["pct"] = w.groupby("Country Code")["pct"].transform(lambda s: s.interpolate(limit_direction="both"))
    w["log_internet"] = np.log(w["pct"].clip(lower=FLOOR))
    cow = {c: ISO3[ov.ISO[n]] for c, n in kg.xd._load.COW_TO_NAME.items() if n in ov.ISO and ov.ISO[n] in ISO3}
    return w.rename(columns={"Country Code": "iso3"})[["iso3", "year", "log_internet"]], cow


def main() -> None:
    w, cow = internet()
    pan = kg.panel()
    for side in ("actor", "target"):
        pan[f"{side}_iso3"] = pan[side].map(cow)
        pan = pan.merge(w.rename(columns={"iso3": f"{side}_iso3", "log_internet": f"{side}_internet"}),
                        how="left", on=[f"{side}_iso3", "year"])
    n0 = len(pan)
    pan = pan.dropna(subset=["actor_internet", "target_internet"])
    print(f"dyad-years: {n0} -> {len(pan)} with Internet data for both states")
    for c in ("actor_internet", "target_internet"):
        pan[c] = (pan[c] - pan[c].mean()) / pan[c].std()
    rows = []
    for last in (2010, 2014):
        d = pan[pan["year"] <= last]
        groups = pd.factorize(d["dyad"])[0]
        for outcome, y in (("military action", "mil"), ("coercive cyber", "coer"), ("espionage", "esp")):
            xs = [f"{y}_lag", "actor_internet", "target_internet"]
            fit = sm.GLM(d[y], sm.add_constant(d[xs].astype(float)), family=sm.families.Binomial()).fit(
                cov_type="cluster", cov_kwds={"groups": groups})
            ci = fit.conf_int()
            for x, term in zip(xs[1:], ("attacker's Internet access (per SD of log)", "target's Internet access (per SD of log)")):
                rows.append({"years": f"2001-{last}", "outcome": outcome, "term": term, "odds_ratio": np.exp(fit.params[x]),
                             "ci_low": np.exp(ci.loc[x, 0]), "ci_high": np.exp(ci.loc[x, 1]), "p": fit.pvalues[x],
                             "n_dyad_years": len(d), "n_outcome": int(d[y].sum())})
    out = pd.DataFrame(rows)
    out.to_csv(ART / "internet_access_models.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
