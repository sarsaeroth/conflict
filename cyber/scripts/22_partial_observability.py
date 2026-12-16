"""Step 22: do the cyber results change when a zero may be an operation nobody caught? (Nieman 2015, 2018; models in methods/partial.py)

A. Directed dyad-years 2001-2014 (script 20's panel), coercive operations and espionage separately. Strategic logit with partial observability:
   the attacker acts or not, expecting to be caught and named with some probability. Is espionage recorded more against better-connected
   targets because they are attacked more, or because they detect more?
B. EuRepoC incidents with a dated attribution. A political response needs a government that knows and one that chooses to answer. Knowing is not a
   player's move, so the split-population logit is used. Are coercive operations answered more once awareness is separated out?

The design and a pass mark for the method were fixed before estimation (beads conflict-ezz.7): on simulated data with our covariates and event
counts, 95% intervals must cover the truth in 90% of draws, the wrong side may be blamed in at most 10%, the right side must be found in 50%.
The simulations leave out dependence within dyads, which favours the method.
Writes artifacts/partial_trial.csv and partial_estimates.csv.
"""
from __future__ import annotations

import importlib
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT.parent / "methods")]
partial = importlib.import_module("partial")
kg, net, vis = (importlib.import_module(m) for m in ("17_kg_comparison", "20_internet_access", "18_visibility"))
ART = ROOT / "artifacts"


def dyad_years() -> pd.DataFrame:
    w, cow = net.internet()
    d = kg.panel()
    for side in ("actor", "target"):
        d[f"{side}_iso3"] = d[side].map(cow)
        d = d.merge(w.rename(columns={"iso3": f"{side}_iso3", "log_internet": f"{side}_internet"}), how="left", on=[f"{side}_iso3", "year"])
    d = d.dropna(subset=["actor_internet", "target_internet"]).reset_index(drop=True)
    for c in ("actor_internet", "target_internet", "year"):
        d[c] = (d[c] - d[c].mean()) / d[c].std()
    return d.assign(const=1.0)


def incidents() -> pd.DataFrame:
    e = vis.load().drop_duplicates("incident_id")
    e = e[e["speed"] != "no dated attribution"]
    return e.assign(const=1.0, coercive=(e["kind"] == "coercive").astype(float), quick=(e["speed"] == "quick").astype(float), victim=e["victim_attributed"].astype(float),
                    responded=e["responded"].astype(int)).reset_index(drop=True)


def main() -> None:
    tr, es = [], []
    with Pool() as pool:
        d = dyad_years()
        for y, name in (("coer", "coercive operations, dyad-years"), ("esp", "espionage, dyad-years")):
            cols = [["actor_internet", "target_internet", "mil_lag", f"{y}_lag", "const"], ["const"], [], ["target_internet", "year", "const"]]
            # order of coefficients: no_act (5), act_caught (1), caught (3)
            cases = {"target_internet": [("more attacks", [0, -.7, -.5, -1.5, 0, -1, 0, 0, 0], 1, 6), ("better detection", [0, 0, -.5, -1.5, 0, -1, .7, 0, 0], 6, 1)]}
            t, e = partial.study(name, "strategic", d, y, cols, ["actor_internet", "target_internet", "mil_lag", f"{y}_lag", "year", "const"], "dyad", ["target_internet", "actor_internet"], cases, 4, pool)
            tr += t; es += e
        i = incidents()
        cols = [["coercive", "quick", "const"], ["coercive", "victim", "const"]]
        cases = {"coercive": [("awareness", [.9, .6, 0, 0, 1.7, -.5], 0, 3), ("willingness to answer", [0, .6, 0, .9, 1.7, -.5], 3, 0)]}
        t, e = partial.study("political response, EuRepoC incidents", "split", i, "responded", cols, ["coercive", "quick", "victim", "const"], "dyad", ["coercive"], cases, 2, pool)
        tr += t; es += e
    t, e = pd.DataFrame(tr), pd.DataFrame(es)
    t.round(3).to_csv(ART / "partial_trial.csv", index=False)
    e.round(4).to_csv(ART / "partial_estimates.csv", index=False)
    print(t.round(2).to_string(index=False)); print(e.drop(columns=["n"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
