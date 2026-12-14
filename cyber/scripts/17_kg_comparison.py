"""Two checks prompted by a full reading of Kostyuk and Gartzke (2024, JCR 68(1)).

That paper finds cyber and conventional operations statistically independent, using
DCID 1.5 and dispute-level MID data in directed dyad-years, 2000-2010. Script 10 finds
coercive cyber incidents and military actions clustered within 90 days. This script asks
whether the two results really disagree.

1. Is the 90-day clustering carried by one dyad, or by one kind of military action?
   Leave one dyad out; drop seizures (which Kostyuk and Gartzke exclude).
2. Does the clustering show up in their design? Directed dyad-year logits with lagged
   and same-year terms, split by kind of cyber operation, for 2001-2010 and 2001-2014.
   Standard errors are clustered by dyad. Their model also has dyad random effects and
   covariates (Internet users, CINC, distance, nuclear status) that are not used here,
   and their population is all rivalry dyads, not only dyads with a DCID incident.

Reads data/processed/dcid_campaigns.csv and data/raw/mid/.
Writes artifacts/cross_domain_leave_out.csv and artifacts/dyad_year_models.csv.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
xd = importlib.import_module("08_cross_domain")
xc = importlib.import_module("10_cross_domain_checks")
_load = xd._load

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
TABLE = "dcid_campaigns.csv"
WINDOW = 90
N_LARGEST = 6
SEIZURE = 15  # MID action code; Kostyuk and Gartzke drop disputes that are seizures


def leave_out(ev: pd.DataFrame) -> pd.DataFrame:
    coer, mil = ev[ev["kind"] == "coercive"], ev[ev["kind"] == "kinetic"]
    big = list(mil["dyad"].value_counts().index[:N_LARGEST])
    big += [d for d in coer["dyad"].value_counts().index[:N_LARGEST] if d not in big]
    name = {r.dyad: f"{_load.COW_TO_NAME[r.actor]}-{_load.COW_TO_NAME[r.target]}" for r in ev.itertuples()}
    cases = [("none", coer, mil)]
    cases += [(f"dyad {name[d]}", coer[coer["dyad"] != d], mil[mil["dyad"] != d]) for d in big]
    action = mil["label"].str.extract(r"action (\d+)")[0].astype(float)
    cases.append(("seizures", coer, mil[action != SEIZURE]))
    out = []
    for label, c, m in cases:
        for seq, trig, fol in (("coercive cyber -> military", c, m), ("military -> coercive cyber", m, c)):
            rng = np.random.default_rng(2026)
            r = xd.follow_rate(trig, fol, "target", WINDOW, "span", rng)
            out.append({"dropped": label, "sequence": seq, "window_days": WINDOW, **r})
    return pd.DataFrame(out)


def panel() -> pd.DataFrame:
    """Directed dyad-years, 2000-2014: did `actor` start an action of each kind against `target`?"""
    cyber = xd.load_cyber(TABLE)
    pairs = {frozenset((r.actor, r.target)) for r in cyber.itertuples()}
    kin = xd.load_kinetic(pairs)
    kin["kind"] = "kinetic"
    ev = pd.concat([cyber, kin], ignore_index=True).dropna(subset=["date", "kind"])
    ev["year"] = ev["date"].dt.year
    ev = ev[ev["year"].between(2000, 2014)]
    rows = []
    for p in sorted(tuple(sorted(p)) for p in pairs):
        for actor, target in (p, p[::-1]):
            for year in range(2000, 2015):
                rows.append({"dyad": f"{p[0]}-{p[1]}", "actor": actor, "target": target, "year": year})
    pan = pd.DataFrame(rows)
    for kind, col in (("kinetic", "mil"), ("coercive", "coer"), ("espionage", "esp")):
        hit = ev[ev["kind"] == kind][["actor", "target", "year"]].drop_duplicates().assign(**{col: 1})
        pan = pan.merge(hit, how="left", on=["actor", "target", "year"])
        pan[col] = pan[col].fillna(0).astype(int)
    # the other side's actions in the same directed dyad-year
    rev = pan.rename(columns={"actor": "target", "target": "actor", "mil": "mil_by_target"})
    pan = pan.merge(rev[["actor", "target", "year", "mil_by_target"]], on=["actor", "target", "year"])
    pan = pan.sort_values(["actor", "target", "year"])
    g = pan.groupby(["actor", "target"])
    for col in ("mil", "coer", "esp", "mil_by_target"):
        pan[f"{col}_lag"] = g[col].shift(1)
    return pan.dropna()


MODELS = [
    ("military by same state, year t", "mil", ["mil_lag", "coer_lag", "esp_lag"], "lagged"),
    ("military by same state, year t", "mil", ["mil_lag", "coer", "esp"], "same year"),
    ("military by the target, year t", "mil_by_target", ["mil_by_target_lag", "coer_lag", "esp_lag"], "lagged"),
    ("military by the target, year t", "mil_by_target", ["mil_by_target_lag", "coer", "esp"], "same year"),
    ("coercive cyber, year t", "coer", ["coer_lag", "mil_lag"], "lagged"),
    ("espionage, year t", "esp", ["esp_lag", "mil_lag"], "lagged"),
]
TERM = {"mil": "military, year t", "mil_lag": "military, year t-1", "mil_by_target_lag": "military by the target, year t-1",
        "coer": "coercive cyber, year t", "coer_lag": "coercive cyber, year t-1",
        "esp": "espionage, year t", "esp_lag": "espionage, year t-1"}


def models(pan: pd.DataFrame) -> pd.DataFrame:
    out = []
    for last in (2010, 2014):
        d = pan[pan["year"] <= last]
        groups = pd.factorize(d["dyad"])[0]
        for outcome, y, xs, timing in MODELS:
            fit = sm.GLM(d[y], sm.add_constant(d[xs].astype(float)), family=sm.families.Binomial()).fit(
                cov_type="cluster", cov_kwds={"groups": groups})
            ci = fit.conf_int()
            for x in xs:
                out.append({"years": f"2001-{last}", "outcome": outcome, "timing": timing, "term": TERM[x],
                            "odds_ratio": np.exp(fit.params[x]), "ci_low": np.exp(ci.loc[x, 0]),
                            "ci_high": np.exp(ci.loc[x, 1]), "p": fit.pvalues[x],
                            "n_dyad_years": len(d), "n_outcome": int(d[y].sum()), "n_term": int(d[x].sum())})
    return pd.DataFrame(out)


def main() -> None:
    ART.mkdir(exist_ok=True)
    lo = leave_out(xc.load_events(TABLE))
    lo.to_csv(ART / "cross_domain_leave_out.csv", index=False)
    print(lo.round(4).to_string(index=False))
    m = models(panel())
    m.to_csv(ART / "dyad_year_models.csv", index=False)
    print(m.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
