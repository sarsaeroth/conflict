"""Cyber step 28: three checks the literature reading suggested (design fixed in conflict-7cq.4 before running).

Re-tests of claims the notebook already makes, so nothing here goes into the combined table.

1. H3 with coercive replies only. Step 15 counts any next campaign from the other side as a reply. Here the next
   campaign must come from the other side AND be coercive itself.
2. H3 among the more severe operations of each kind (severity at or above the median of its own kind), because minor
   espionage is the kind least likely to be recorded at all (Weidmann 2016 on reporting that depends on the predictor).
3. Kostyuk and Gartzke's dyad-year design on all rival pairs. Step 17 used only pairs with a recorded cyber incident;
   their population is every rivalry. Here: Thompson and Dreyer's strategic rivalries active in the year (the last year
   of their list, 2010, counts as still running), plus the pairs with a DCID incident in every year.

Reads data/processed/ (dcid_campaigns, eurepoc_incidents), data/raw/mid/ and data/raw/rivalries/td_rivalries.rda, which it
fetches from the peacesciencer package's public GitHub repository if absent (kept out of git: the package is GPL-2 and
says nothing separate about the table).
Writes artifacts/literature_checks.csv and literature_checks_dyad_years.csv.
"""
from __future__ import annotations

import hashlib
import importlib
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
RAW, ART = ROOT / "data" / "raw", ROOT / "artifacts"
URL = "https://raw.githubusercontent.com/svmiller/peacesciencer/master/data/td_rivalries.rda"
SHA = "06875a5100a9aaf83a073d6b78078722be7a0ef1c8a851ee31ad36914553c68b"
FIRST, LAST = 2000, 2014


def rivalries() -> pd.DataFrame:
    import pyreadr
    f = RAW / "rivalries" / "td_rivalries.rda"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(URL, headers={"User-Agent": "research-script"})
        f.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    got = hashlib.sha256(f.read_bytes()).hexdigest()
    if got != SHA:
        print(f"note: the rivalry table has changed since 2026-12-25 (sha256 {got})")
    r = pyreadr.read_r(str(f))["td_rivalries"]
    end = r["endyear"].where(r["endyear"] < r["endyear"].max(), 9999)     # still running when the list ends
    r = r.assign(endyear=end)[(end >= FIRST) & (r["styear"] <= LAST)]
    return r[["ccode1", "ccode2", "styear", "endyear"]].astype(int)


def reply_checks() -> list[dict]:
    s15 = importlib.import_module("15_robustness")
    camp, eur = s15.dcid("dcid_campaigns.csv"), s15.eurepoc()
    precise = eur[~eur["date_year_only"]]
    rows = []

    def strict(df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values(["dyad", "date", "incident_id"]).reset_index(drop=True)
        g = df.groupby("dyad")
        df["next_is_reply"] = (df["side"] != g["side"].shift(-1)) & (g["kind"].shift(-1) == "coercive")
        return df[g.cumcount(ascending=False) > 0]

    def three(check: str, name: str, d: pd.DataFrame) -> None:
        d = d.assign(year=d["date"].dt.year)
        rows.append(s15.two(check, name, "all campaigns", d, "kind", "next_is_reply", "coercive", "espionage"))
        rows.append(s15.cmh(check, name, "stratified by dyad", d, "kind", "next_is_reply", "coercive", "espionage"))
        rows.append(s15.cmh(check, name, "stratified by start year", d, "kind", "next_is_reply", "coercive", "espionage", by="year"))

    three("1 coercive replies only", "DCID", strict(camp))
    three("1 coercive replies only", "EuRepoC precise dates", strict(precise))
    k = camp.dropna(subset=["kind"])
    top = k[k["severity"] >= k.groupby("kind")["severity"].transform("median")]
    three("2 severity at or above the median of its kind", "DCID", s15.seq(top))
    for r in rows:
        r["cut"] = ""
    rows[-3]["cut"] = "; ".join(f"{a}: severity {b:g} or more, {int(c)} of {int(n)} campaigns" for a, b, c, n in
                                zip(*[k.groupby("kind")["severity"].median().index, k.groupby("kind")["severity"].median(),
                                      top.groupby("kind").size(), k.groupby("kind").size()]))
    return rows


def dyad_years() -> pd.DataFrame:
    s17 = importlib.import_module("17_kg_comparison")
    xd = s17.xd
    cyber = xd.load_cyber(s17.TABLE)
    cyber_pairs = {frozenset((r.actor, r.target)) for r in cyber.itertuples()}
    riv = rivalries()
    active = {}                                   # pair -> set of years in the population
    for p in cyber_pairs:
        active[p] = set(range(FIRST, LAST + 1))
    for r in riv.itertuples():
        p = frozenset((r.ccode1, r.ccode2))
        active.setdefault(p, set()).update(range(max(FIRST, r.styear), min(LAST, r.endyear) + 1))
    pairs = set(active)
    kin = xd.load_kinetic(pairs)
    kin["kind"] = "kinetic"
    ev = pd.concat([cyber, kin], ignore_index=True).dropna(subset=["date", "kind"])
    ev["year"] = ev["date"].dt.year
    ev = ev[ev["year"].between(FIRST, LAST)]
    rows = []
    for p in sorted(tuple(sorted(p)) for p in pairs):
        for actor, target in (p, p[::-1]):
            for year in sorted(active[frozenset(p)]):
                rows.append({"dyad": f"{p[0]}-{p[1]}", "actor": actor, "target": target, "year": year})
    pan = pd.DataFrame(rows)
    for kind, col in (("kinetic", "mil"), ("coercive", "coer"), ("espionage", "esp")):
        hit = ev[ev["kind"] == kind][["actor", "target", "year"]].drop_duplicates().assign(**{col: 1})
        pan = pan.merge(hit, how="left", on=["actor", "target", "year"])
        pan[col] = pan[col].fillna(0).astype(int)
    rev = pan.rename(columns={"actor": "target", "target": "actor", "mil": "mil_by_target"})
    pan = pan.merge(rev[["actor", "target", "year", "mil_by_target"]], on=["actor", "target", "year"]).sort_values(["actor", "target", "year"])
    g = pan.groupby(["actor", "target"])
    prev = g["year"].shift(1)
    for col in ("mil", "coer", "esp", "mil_by_target"):
        pan[f"{col}_lag"] = g[col].shift(1).where(prev == pan["year"] - 1)       # a lag only from the year before
    pan = pan.dropna()
    m = s17.models(pan)
    m.insert(0, "population", f"all rival pairs: {len(pairs)} pairs, of which {len(cyber_pairs)} with a recorded cyber incident")
    return m


def main() -> None:
    pd.DataFrame(reply_checks()).to_csv(ART / "literature_checks.csv", index=False)
    m = dyad_years()
    m.to_csv(ART / "literature_checks_dyad_years.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 90)
    print(pd.read_csv(ART / "literature_checks.csv").round(4).to_string(index=False), "\n")
    print(m.drop(columns="population").round(3).to_string(index=False))
    print(m["population"].iloc[0])
    print("""
Caveats
- Coverage: DCID records operations between rivals only and ends in 2020; the rivalry list ends in 2010, and rivalries running
  then are taken as running to 2014. Pairs with no recorded cyber incident add many dyad-years with nothing in them.
- Coding: 'coercive' is DCID's disruption and degradation; the severity cut is the median of each kind, so it differs by kind.
- Design: with a stricter reply or half the sample the tests have less power, so a result that loses significance may only have
  lost its sample. The dyad-year models have no covariates and no dyad effects, unlike Kostyuk and Gartzke's.
- Unobservable: operations never recorded, and replies made in other ways.""")


if __name__ == "__main__":
    main()
