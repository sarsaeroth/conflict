"""Sabotage step 02: dated aid announcements for Ukraine, by donor.

The first of the 'trigger' series: things European states did that Russia might answer.

Source: Kiel Institute, Ukraine Support Tracker, release 32 (24 January 2022 to 31 October
2026). Cite as Trebesch et al., "The Ukraine Support Tracker: Which countries help Ukraine
and how?", Kiel Working Paper 2218. The spreadsheet (14 MB) is not in the repository;
download it from https://www.ifw-kiel.de/publications/ukraine-support-tracker-data-20758
into data/raw/kiel/.

The tracker's main sheet has one row per item within an announcement. This collapses it to
one row per announcement (activity), keeping the day it was announced.

Writes data/processed/aid_announcements.csv, aid_by_donor_month.csv and aid_country_summary.csv
(the tracker's own totals by donor with 2021 GDP).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data" / "raw" / "kiel" / "Ukraine_Support_Tracker_Release_32.xlsx", ROOT / "data" / "processed"


def main() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = pd.read_excel(RAW, sheet_name="Bilateral Assistance, MAIN DATA")
    d["announcement_date"] = pd.to_datetime(d["announcement_date"], errors="coerce")
    d["eur"] = pd.to_numeric(d["tot_activity_value_EUR"], errors="coerce")
    undated = int(d["announcement_date"].isna().sum())
    d = d[d["announcement_date"].notna()]
    g = d.groupby("activity_id", sort=True)
    a = pd.DataFrame({
        "donor": g["donor"].first(), "date": g["announcement_date"].min().dt.date,
        "aid_type": g["aid_type_general"].agg(lambda s: "; ".join(sorted(set(s)))),
        "measure": g["measure"].agg(lambda s: "; ".join(sorted(set(s)))),
        "value_eur": g["eur"].sum(min_count=1), "items": g.size(),
        "heavy_weapon": g["item_type"].agg(lambda s: bool(s.astype(str).str.contains("heavy", case=False).any())),
        "explanation": g["explanation"].first().astype(str).str.replace(r"\s+", " ", regex=True).str.slice(0, 300),
    }).reset_index().sort_values(["date", "activity_id"], kind="stable")
    a["military"] = a["aid_type"].str.contains("Military")
    a.to_csv(PROC / "aid_announcements.csv", index=False)
    m = a.assign(month=pd.to_datetime(a["date"]).dt.to_period("M").astype(str))
    bm = m.groupby(["donor", "month"]).agg(announcements=("activity_id", "size"), military_announcements=("military", "sum"),
                                           value_eur=("value_eur", "sum")).reset_index()
    bm.to_csv(PROC / "aid_by_donor_month.csv", index=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cs = pd.read_excel(RAW, sheet_name="Country Summary (€)", header=None).iloc[9:, [1, 2, 3, 6, 7, 13]]
    cs.columns = ["donor", "eu_member", "in_europe", "military_alloc_eur_bn", "total_alloc_eur_bn", "gdp_2021_eur_bn"]
    cs = cs[cs["donor"].isin(set(a["donor"])) & pd.to_numeric(cs["gdp_2021_eur_bn"], errors="coerce").notna()].copy()
    for c in cs.columns[1:]:
        cs[c] = pd.to_numeric(cs[c], errors="coerce")
    cs["military_alloc_pct_gdp"] = 100 * cs["military_alloc_eur_bn"] / cs["gdp_2021_eur_bn"]
    cs["total_alloc_pct_gdp"] = 100 * cs["total_alloc_eur_bn"] / cs["gdp_2021_eur_bn"]
    cs.sort_values("donor").to_csv(PROC / "aid_country_summary.csv", index=False)

    print(f"{len(a)} announcements by {a['donor'].nunique()} donors, {a['date'].min()} to {a['date'].max()}; {undated} item rows had no date")
    print(f"military: {int(a['military'].sum())}; with a value in euros: {int(a['value_eur'].notna().sum())}")
    print("\nannouncements by year\n", pd.to_datetime(a["date"]).dt.year.value_counts().sort_index().to_string())
    top = a.groupby("donor").agg(n=("activity_id", "size"), military=("military", "sum"), eur_bn=("value_eur", lambda s: s.sum() / 1e9))
    print("\nlargest donors by value\n", top.sort_values("eur_bn", ascending=False).head(15).round(1).to_string())
    print("""
Caveats
- Coverage: government-to-government aid from 44 donors (EU members, G7 and a few others,
  and EU institutions); private aid and most intelligence support are not in it.
- Coding: the date is the public announcement, which can trail the decision and precede
  delivery by months. Values are the tracker's own estimates, summed over an announcement's
  items where it gives them at that level; item-level values are not added in.
- Unobservable: aid given quietly, which is exactly the kind a donor fearing reprisal would
  choose to give.""")


if __name__ == "__main__":
    main()
