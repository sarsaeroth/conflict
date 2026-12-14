"""Sabotage step 01: load the Leiden 'Russian Operations Against Europe' event list.

Source: Schuurman, Bart (2026), Russian Operations Against Europe Dataset, 2022-2025,
Harvard Dataverse, doi:10.7910/DVN/TQ0FMQ, version 4 (12 January 2026), CC BY 4.0.

What the file is: one row per operation in the physical domain that the author links to
Russia and to the invasion of Ukraine. Two things shape every later test:
- Dates are a year and a month, never a day. A third of the rows are operations that ran
  over a span of months (many are coded as a whole calendar year).
- A row can name several countries, or a sea.

Reads data/raw/leiden/RussianOps_12JAN26.xlsx.
Writes data/processed/leiden_events.csv (one row per event),
leiden_event_countries.csv (one row per event and country) and leiden_excluded.csv
(incidents the author considered and left out, with the reason).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data" / "raw" / "leiden" / "RussianOps_12JAN26.xlsx", ROOT / "data" / "processed"
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
SEAS = {"Baltic Sea", "North Sea"}
RENAME = {"The Netherlands": "Netherlands"}
# Kinds of event that do physical harm or try to; the rest are influence, reconnaissance and migration pressure.
KINETIC = {"Sabotage", "Sabotage (attempt)", "Arson", "Vandalism", "Terrorism", "Assassination", "Assassination (plot)", "Assassination (attempt)"}


def month_start(year: int, value, fallback: int | None) -> pd.Timestamp | None:
    """A range boundary is a date, a month name, or missing ('Unknown', blank, 'DNA')."""
    if isinstance(value, pd.Timestamp) or hasattr(value, "year"):
        return pd.Timestamp(value)
    if isinstance(value, str) and value.strip() in MONTHS:
        return pd.Timestamp(year, MONTHS.index(value.strip()) + 1, 1)
    return pd.Timestamp(year, fallback, 1) if fallback else None


def main() -> None:
    PROC.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = pd.read_excel(RAW, sheet_name="EventData")
        ex = pd.read_excel(RAW, sheet_name="Excluded")
        ws = openpyxl.load_workbook(RAW)["EventData"]
    links = {c.row - 2: c.hyperlink.target for row in ws.iter_rows(min_row=2) for c in row if c.hyperlink and c.column == 6}
    d = d[d["IncidentYear"].notna()].copy()          # rows below the data are the author's to-do notes
    rows, pairs = [], []
    for i, r in d.iterrows():
        year = int(r["IncidentYear"])
        month = MONTHS.index(r["IncidentMonth"]) + 1 if r["IncidentMonth"] in MONTHS else None
        is_range = r["IncidentDateRange"] == "Yes"
        start = month_start(year, r["IncidentDateStart"], month) if is_range else (pd.Timestamp(year, month, 1) if month else None)
        end = month_start(year, r["IncidentDateEnd"], None) if is_range else start
        if is_range and end is not None:
            end = end + pd.offsets.MonthEnd(0)
        elif end is not None:
            end = end + pd.offsets.MonthEnd(0)
        places = [RENAME.get(p.strip(), p.strip()) for p in str(r["Where"]).split(";") if p.strip()]
        countries = [p for p in places if p not in SEAS]
        months = None if start is None or end is None else (end.year - start.year) * 12 + end.month - start.month + 1
        rows.append({
            "event_id": i + 1, "year": year, "month": month, "is_span": is_range,
            "start": start.date() if start is not None else None, "end": end.date() if end is not None else None, "span_months": months,
            "what": " ".join(str(r["What"]).split()), "source_url": links.get(i),
            "places": "; ".join(places), "n_countries": len(countries), "at_sea": any(p in SEAS for p in places),
            "category": r["EventCategory"], "category2": r["EventCategory2"], "kinetic": r["EventCategory"] in KINETIC,
            "goal": r["ApparentGoal1"], "goal2": r["ApparentGoal2"], "target": r["TargetType"], "target2": r["TargetType2"],
            "disposable_agents": r["DisposableAgentsInvolved"], "flagged_for_discussion": r["For discussion"] == "Yes",
            "note": r["Note"],
        })
        pairs += [{"event_id": i + 1, "place": p, "is_sea": p in SEAS} for p in places]
    ev, pc = pd.DataFrame(rows), pd.DataFrame(pairs)
    ev[["month", "span_months"]] = ev[["month", "span_months"]].astype("Int64")
    ev.to_csv(PROC / "leiden_events.csv", index=False)
    pc.to_csv(PROC / "leiden_event_countries.csv", index=False)
    ex = ex[ex["ExIncidentYear"].notna()].iloc[:, :5]
    ex.columns = ["year", "month", "countries", "what", "why_excluded"]
    ex["year"] = ex["year"].astype(int)
    ex.to_csv(PROC / "leiden_excluded.csv", index=False)

    print(f"{len(ev)} events, {int(ev['is_span'].sum())} of them spans of months; {len(ex)} excluded incidents listed")
    print(f"dated to a single month: {int((~ev['is_span'] & ev['month'].notna()).sum())}; kinetic and single-month: {int((ev['kinetic'] & ~ev['is_span']).sum())}")
    print("\nby year and kind\n", pd.crosstab(ev["category"], ev["year"], margins=True).to_string())
    print("\nspan length in months\n", ev.loc[ev["is_span"], "span_months"].describe().round(1).to_string())
    print("\nevents by place (an event counts once for each place named)\n", pc["place"].value_counts().head(15).to_string())
    print("""
Caveats
- Coverage: one researcher's list from open sources, to the end of 2025; the author calls it
  speculative and incomplete. Cyber operations and espionage are left out unless they had a
  physical effect. Inclusion needs an official link to Russia, a fit with an officially
  suspected pattern, or documentary evidence from journalists.
- Coding: month precision only; a span coded as a whole year marks an activity that ran through
  that year, not an event. The kinetic flag is this project's grouping, not the author's.
- Unobservable: operations never detected or never linked to Russia; and incidents wrongly
  linked, which the author's 'Excluded' sheet shows is a live risk.""")


if __name__ == "__main__":
    main()
