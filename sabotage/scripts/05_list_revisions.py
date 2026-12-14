"""Sabotage step 05: how much did the Leiden list change between its two editions?

The list was published on 30 December 2024 and again on 12 January 2026. Comparing the two
for the years both cover (2022-2024) shows how many events were only recognised later and how
many were withdrawn. That matters for any claim about the trend: the latest year in a list
of this kind is always incomplete, and by how much can be estimated from what happened to
the previous latest year.

Events are matched on their description: identical text first, then the closest remaining
description within the same year if the similarity is 0.6 or more (a fixed rule; the matches
are written out so they can be read).

Reads data/raw/leiden/RussianOps_30DEC24.xlsx and RussianOps_12JAN26.xlsx.
Writes artifacts/revisions_by_year.csv, revisions_matches.csv.
"""
from __future__ import annotations

import difflib
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, ART = ROOT / "data" / "raw" / "leiden", ROOT / "artifacts"
THRESHOLD = 0.6


def load(name: str) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = pd.read_excel(RAW / name, sheet_name="EventData")
    d = d[pd.to_numeric(d["IncidentYear"], errors="coerce").notna()].copy()
    d["year"] = d["IncidentYear"].astype(int)
    d["what"] = d["What"].astype(str).str.split().str.join(" ")
    return d[["year", "what", "EventCategory"]].reset_index(drop=True)


def main() -> None:
    old, new = load("RussianOps_30DEC24.xlsx"), load("RussianOps_12JAN26.xlsx")
    new = new[new["year"] <= 2024].reset_index(drop=True)
    pairs, used = [], set()
    for i, r in old.iterrows():                                   # identical text
        hit = [j for j in new.index[(new["what"] == r["what"]) & (new["year"] == r["year"])] if j not in used]
        if hit:
            used.add(hit[0])
            pairs.append((i, hit[0], 1.0))
    matched_old = {p[0] for p in pairs}
    cands = []
    for i, r in old.iterrows():
        if i in matched_old:
            continue
        for j, s in new[new["year"] == r["year"]].iterrows():
            if j not in used:
                cands.append((difflib.SequenceMatcher(None, r["what"].lower(), s["what"].lower()).ratio(), i, j))
    for score, i, j in sorted(cands, key=lambda c: (-c[0], c[1], c[2])):   # best remaining pairs first
        if score < THRESHOLD:
            break
        if i in matched_old or j in used:
            continue
        matched_old.add(i)
        used.add(j)
        pairs.append((i, j, score))
    m = pd.DataFrame([{"year": old.loc[i, "year"], "similarity": round(s, 3), "edition_2024": old.loc[i, "what"], "edition_2026": new.loc[j, "what"]}
                      for i, j, s in sorted(pairs)])
    m.to_csv(ART / "revisions_matches.csv", index=False)
    rows = []
    for y in (2022, 2023, 2024):
        o, n = int((old["year"] == y).sum()), int((new["year"] == y).sum())
        kept = int((m["year"] == y).sum())
        rows.append({"year": y, "in_2024_edition": o, "in_2026_edition": n, "in_both": kept, "withdrawn": o - kept, "added_later": n - kept,
                     "share_of_final_count_known_at_first_edition": kept / n if n else float("nan")})
    t = pd.DataFrame(rows)
    tot = t[["in_2024_edition", "in_2026_edition", "in_both", "withdrawn", "added_later"]].sum()
    t.to_csv(ART / "revisions_by_year.csv", index=False)
    print(t.round(3).to_string(index=False))
    print(f"\nall three years: {tot['in_both']} in both, {tot['withdrawn']} withdrawn, {tot['added_later']} added later; "
          f"{int((m['similarity'] < 1).sum())} of the matches rest on similar, not identical, wording")
    print("""
Caveats
- Coverage: two editions by the same author; this measures how the list changed, not how
  complete it is.
- Coding: matching is on wording. A rewritten description can be missed and counted as one
  withdrawal plus one addition, which overstates both; revisions_matches.csv lists the pairs.
- Unobservable: events neither edition records.""")


if __name__ == "__main__":
    main()
