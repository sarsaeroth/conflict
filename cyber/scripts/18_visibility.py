"""Is "coercive operations get answered more" only "known operations get answered more"?

A disruptive operation announces itself. Espionage enters the record when someone finds
it, often years later, and a victim cannot answer what it has not found. EuRepoC records
when each incident was attributed, so the comparison can be made among incidents that
became known equally fast.

`quick` = first attribution in the calendar year the incident started (attribution dates
are often known only to the year, so nothing finer is used).
`victim_attributed` = the receiver or its government made an attribution.

Reads data/processed/eurepoc_incidents.csv and the EuRepoC attribution file.
Writes artifacts/visibility.csv and artifacts/visibility_logit.csv.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw" / "eurepoc", ROOT / "data" / "processed", ROOT / "artifacts"
VICTIM = {"Attribution by receiver government / state entity", "Receiver attributes attacker"}


def load() -> pd.DataFrame:
    e = pd.read_csv(PROC / "eurepoc_incidents.csv", parse_dates=["date"])
    e = e[e["kind"].isin(["coercive", "espionage"])]
    a = pd.read_csv(RAW / "eurepoc_attribution_dataset_1.3.csv", low_memory=False)
    first = a.groupby("incident_id")["attribution_year"].min().rename("attr_year")
    victim = a["attribution_basis"].isin(VICTIM).groupby(a["incident_id"]).any().rename("victim_attributed")
    e = e.join(first, on="incident_id").join(victim, on="incident_id")
    e["victim_attributed"] = e["victim_attributed"].fillna(False).astype(bool)
    e["lag_years"] = (e["attr_year"] - e["date"].dt.year).clip(lower=0)
    e["speed"] = np.where(e["lag_years"].isna(), "no dated attribution", np.where(e["lag_years"] == 0, "quick", "slow"))
    return e


def rate(test: str, stratum: str, df: pd.DataFrame, outcome: str) -> dict:
    x, y = (df[df["kind"] == k][outcome].astype(bool) for k in ("coercive", "espionage"))
    t = [[int(x.sum()), int((~x).sum())], [int(y.sum()), int((~y).sum())]]
    p = stats.fisher_exact(t).pvalue if min(len(x), len(y)) else np.nan
    return {"test": test, "stratum": stratum, "outcome": outcome, "n_coercive": len(x), "rate_coercive": x.mean(),
            "n_espionage": len(y), "rate_espionage": y.mean(), "odds_ratio": np.nan, "p": p}


def pooled(test: str, df: pd.DataFrame, outcome: str, by: str) -> dict:
    tables = []
    for _, g in df.groupby(by):
        t = pd.crosstab(g["kind"] == "coercive", g[outcome].astype(bool)).reindex(
            index=[True, False], columns=[True, False], fill_value=0)
        if t.sum(axis=1).min() > 0:
            tables.append(t.to_numpy())
    st = StratifiedTable(tables)
    return {"test": test, "stratum": f"pooled within {by}", "outcome": outcome, "n_coercive": np.nan,
            "rate_coercive": np.nan, "n_espionage": np.nan, "rate_espionage": np.nan,
            "odds_ratio": st.oddsratio_pooled, "p": st.test_null_odds().pvalue}


def main() -> None:
    e = load()
    inc = e.drop_duplicates("incident_id")
    rows = []
    # how visible is each kind?
    dated = inc[inc["speed"] != "no dated attribution"].assign(quick=lambda d: d["speed"] == "quick")
    rows.append(rate("attributed in the year it started", "all incidents with a dated attribution", dated, "quick"))
    rows.append(rate("attributed by the victim", "all incidents", inc, "victim_attributed"))
    # political response, among equally visible incidents
    rows.append(rate("political response", "all incidents", inc, "responded"))
    for s in ("quick", "slow"):
        rows.append(rate("political response", f"attribution {s}", inc[inc["speed"] == s], "responded"))
    rows.append(pooled("political response", dated, "responded", "speed"))
    for v, label in ((True, "victim attributed it"), (False, "victim did not attribute it")):
        rows.append(rate("political response", label, inc[inc["victim_attributed"] == v], "responded"))
    rows.append(pooled("political response", inc, "responded", "victim_attributed"))
    # next incident is a reply, precisely dated incidents only
    p = e[~e["date_year_only"]].sort_values(["dyad", "date", "incident_id"]).reset_index(drop=True)
    p["next_is_reply"] = p["side"] != p.groupby("dyad")["side"].shift(-1)
    p = p[p.groupby("dyad").cumcount(ascending=False) > 0]
    rows.append(rate("next incident is a reply", "precise dates", p, "next_is_reply"))
    for s in ("quick", "slow"):
        rows.append(rate("next incident is a reply", f"precise dates, attribution {s}", p[p["speed"] == s], "next_is_reply"))
    rows.append(pooled("next incident is a reply", p[p["speed"] != "no dated attribution"], "next_is_reply", "speed"))
    out = pd.DataFrame(rows)
    out.to_csv(ART / "visibility.csv", index=False)
    print(out.round(4).to_string(index=False))

    # one model: kind, speed and victim attribution together, standard errors clustered by dyad
    d = dated.assign(coercive=(dated["kind"] == "coercive").astype(float), quick=dated["quick"].astype(float),
                     victim=dated["victim_attributed"].astype(float))
    xs = ["coercive", "quick", "victim"]
    fit = sm.GLM(d["responded"].astype(float), sm.add_constant(d[xs]), family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["dyad"])[0]})
    ci = fit.conf_int()
    lg = pd.DataFrame([{"outcome": "political response", "term": x, "odds_ratio": np.exp(fit.params[x]),
                        "ci_low": np.exp(ci.loc[x, 0]), "ci_high": np.exp(ci.loc[x, 1]), "p": fit.pvalues[x],
                        "n": len(d)} for x in xs])
    lg.to_csv(ART / "visibility_logit.csv", index=False)
    print(lg.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
