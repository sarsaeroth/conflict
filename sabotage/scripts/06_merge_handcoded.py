"""Sabotage step 06: one incident table with exact dates and official responses.

Joins the Leiden list (step 01) to the hand-coded dates and responses in
data/raw/handcoded/batch_1..4.csv and the flags in data/raw/handcoded/flags.csv (both are
source files: coded on 2026-12-14 from open sources, with a URL for every date).

Adds, per event:
- the flags (doubtful, duplicate, russia_not_named, not_an_incident, not_deniable,
  not_found, list_error), one true/false column each;
- `clean`: not doubtful, not a duplicate, not a standing condition, not found missing, and
  not openly done. This is the set a careful reader would accept as a Russian-linked
  deniable operation;
- `discrete`: a single dated act (day or week precision, not a span of months);
- `official`: a named official, prosecutor or court publicly linked it to Russia (or, with
  russia_not_named, to another state or an unnamed one);
- days from the incident to each response.

Writes data/processed/incidents.csv and artifacts/incidents_summary.csv.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw" / "handcoded", ROOT / "data" / "processed", ROOT / "artifacts"
FLAGS = ["doubtful", "duplicate", "russia_not_named", "not_an_incident", "not_deniable", "not_found", "list_error"]
DATES = ["incident_date", "incident_end_date", "public_date", "first_official_attribution_date", "arrest_date",
         "charge_or_trial_date", "conviction_date", "expulsion_date", "sanctions_date", "other_response_date"]
OFFICIAL = ["official_definite", "official_suspected", "court"]
# words in `other_response` that mark a step aimed at Russia or at the means used, as against an inquiry at home
OUTWARD = r"summon|sanction|expel|closed|closure|seiz|board|detain|escort|NATO|consulate"


def main() -> None:
    lei = pd.read_csv(PROC / "leiden_events.csv")
    hand = pd.concat([pd.read_csv(RAW / f"batch_{k}.csv") for k in (1, 2, 3, 4)], ignore_index=True)
    assert hand["event_id"].is_unique and set(hand["event_id"]) == set(lei["event_id"])
    for c in DATES:
        hand[c] = pd.to_datetime(hand[c], format="%Y-%m-%d")
    fl = pd.read_csv(RAW / "flags.csv", comment="#")
    d = lei[["event_id", "year", "month", "is_span", "places", "n_countries", "at_sea", "category", "kinetic", "what"]].merge(hand, on="event_id")
    for f in FLAGS:
        d[f] = d["event_id"].isin(fl.loc[fl["flag"] == f, "event_id"])
    dup = fl[fl["flag"] == "duplicate"].drop_duplicates("event_id").set_index("event_id")["other_id"]
    d["duplicate_of"] = d["event_id"].map(dup).astype("Int64")
    d["clean"] = ~(d["doubtful"] | d["duplicate"] | d["not_an_incident"] | d["not_found"] | d["not_deniable"])
    d["discrete"] = d["incident_date_precision"].isin(["day", "week"]) & ~d["is_span"].astype(bool)
    d["official"] = d["attribution_level"].isin(OFFICIAL)
    d["arrests"] = d["arrest_date"].notna() | (pd.to_numeric(d["arrests_n"], errors="coerce") > 0)
    d["convicted"] = d["conviction_date"].notna()
    d["outward_response"] = (d["expulsion_date"].notna() | d["sanctions_date"].notna()
                             | d["other_response"].fillna("").str.contains(OUTWARD, case=False, regex=True))
    for name, col in (("public", "public_date"), ("attribution", "first_official_attribution_date"), ("arrest", "arrest_date"),
                      ("charge", "charge_or_trial_date"), ("conviction", "conviction_date")):
        d[f"days_to_{name}"] = (d[col] - d["incident_date"]).dt.days.astype("Int64")
    d = d.sort_values("event_id")
    d.to_csv(PROC / "incidents.csv", index=False, date_format="%Y-%m-%d")

    rows = []
    for label, m in (("all events", d["event_id"] > 0), ("clean", d["clean"]), ("clean and discrete", d["clean"] & d["discrete"]),
                     ("clean, discrete, destructive", d["clean"] & d["discrete"] & d["kinetic"].astype(bool))):
        s = d[m]
        rows.append({"set": label, "events": len(s), "dated_to_day": int((s["incident_date_precision"] == "day").sum()),
                     "official_or_court": int(s["official"].sum()), "official_naming_russia": int((s["official"] & ~s["russia_not_named"]).sum()),
                     "arrests": int(s["arrests"].sum()), "convicted": int(s["convicted"].sum()), "outward_response": int(s["outward_response"].sum())})
    t = pd.DataFrame(rows)
    t.to_csv(ART / "incidents_summary.csv", index=False)
    print(t.to_string(index=False))
    print("\nflags:", {f: int(d[f].sum()) for f in FLAGS})
    print("clean discrete events by year:", d[d["clean"] & d["discrete"]].groupby(d["incident_date"].dt.year.astype("Int64")).size().to_dict())
    neg = d[(d[[c for c in d.columns if c.startswith("days_to_")]] < 0).any(axis=1)]
    print(f"{len(neg)} events have a response dated before the incident (a plot foiled, or a campaign exposed, before the coded act): "
          f"{neg['event_id'].tolist()}")
    print("""
Caveats
- Coverage: the Leiden list only (146 events); about half of each year's events reach the
  list a year or more late (step 05), so 2025 is incomplete.
- Coding: one coder per event, working from open sources on one day; several large outlets
  refused automated access, so some dates rest on secondary reports (see each row's notes
  and the batch_*_coder_notes.txt files). Flags are a reader's judgement, not a ruling.
- Unobservable: operations never made public, and responses never announced.""")


if __name__ == "__main__":
    main()
