"""Step 17: do the targeting results change when a month without an operation may be one nobody caught? (Nieman 2015, 2018; models in methods/partial.py)

Unit: 31 European states by 48 months, 2022-2025. Outcome: at least one operation on the Leiden list starting that month. Strategic logit with partial
observability: Russia acts or not, expecting to be caught and named with some probability. Do larger economies and border states see more operations
because they are attacked more? Democracy stands for detection and naming only; the border and military aid for Russia's choice only; size for both.

Design and pass mark fixed before estimation (beads conflict-ezz.7). With 31 states the covariates vary almost only between states, so the 1,488 rows
hold far less information than their number suggests. Writes artifacts/partial_trial.csv and partial_estimates.csv.
"""
from __future__ import annotations

import importlib
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT.parent / "methods")]
partial = importlib.import_module("partial")
three = importlib.import_module("03_who_is_targeted")
PROC, ART = ROOT / "data" / "processed", ROOT / "artifacts"


def panel() -> pd.DataFrame:
    c = pd.read_csv(PROC / "aid_country_summary.csv")
    c = c[(c["in_europe"] == 1) & ~c["donor"].str.startswith("EU (")].rename(columns={"donor": "country"})
    c["size"], c["border"], c["aid"] = np.log2(c["gdp_2021_eur_bn"]), c["country"].isin(three.BORDER).astype(float), c["military_alloc_pct_gdp"]
    v = pd.read_csv(ROOT / "data" / "raw" / "regime_vdem_owid" / "electoral-democracy-index.csv").rename(columns={"electdem_vdem__estimate_best": "democracy"})
    v["entity"] = v["entity"].replace({"Czechia": "Czech Republic"}) if "Czech Republic" in set(c["country"]) else v["entity"]
    v = v[["entity", "year", "democracy"]].assign(year=v["year"] + 1)
    d = c[["country", "size", "border", "aid"]].merge(pd.DataFrame([(y, m) for y in range(2022, 2026) for m in range(1, 13)], columns=["year", "month"]), how="cross")
    d = d.merge(v.rename(columns={"entity": "country"}), how="left", on=["country", "year"])
    assert d["democracy"].notna().all(), sorted(set(d.loc[d["democracy"].isna(), "country"]))
    ev = pd.read_csv(PROC / "leiden_events.csv").merge(pd.read_csv(PROC / "leiden_event_countries.csv"), on="event_id").rename(columns={"place": "country"})
    hit = ev[["country", "year", "month"]].drop_duplicates().assign(hit=1)
    d = d.merge(hit, how="left", on=["country", "year", "month"])
    d["hit"] = d["hit"].fillna(0).astype(int)
    for x in ("size", "aid", "democracy"):
        d[x] = (d[x] - d[x].mean()) / d[x].std()
    return d.assign(const=1.0)


def main() -> None:
    d = panel()
    cols = [["size", "border", "aid", "const"], ["const"], [], ["size", "democracy", "const"]]
    # order of coefficients: no_act (4), act_caught (1), caught (3)
    cases = {"size": [("more attacks", [-.7, -1, 0, 0, -1, 0, .3, 0], 0, 5), ("better detection", [0, -1, 0, 0, -1, .7, .3, 0], 5, 0)]}
    with Pool() as pool:
        t, e = partial.study("operations, state-months", "strategic", d, "hit", cols, ["size", "border", "aid", "democracy", "const"], "country", ["size", "border", "aid"], cases, 3, pool)
    t, e = pd.DataFrame(t), pd.DataFrame(e)
    t.round(3).to_csv(ART / "partial_trial.csv", index=False)
    e.round(4).to_csv(ART / "partial_estimates.csv", index=False)
    print(t.round(2).to_string(index=False)); print(e.drop(columns=["n"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
