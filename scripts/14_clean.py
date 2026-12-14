"""Data cleaning: collapse split campaigns in DCID and report date precision.

DCID records one incident per named campaign and victim dyad, with sub-splits,
so a single operation can appear several times with the same start date
(ProjectSauron_A / ProjectSauron_B). Those records are not independent. Here
every set of records sharing dyad, start date and initiator becomes one
campaign: highest severity, and the objective of the highest-severity record.

Writes data/processed/dcid_campaigns.csv (same columns as dcid_v2_normalized.csv
plus n_records) and artifacts/data_quality.csv.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC, ART = ROOT / "data" / "processed", ROOT / "artifacts"


def main() -> None:
    d = pd.read_csv(PROC / "dcid_v2_normalized.csv", parse_dates=["start", "end"])
    known = d[d["initiator_side"].isin(["A", "B"])].copy()
    known = known.sort_values(["dyad", "start", "initiator_side", "severity", "incident_id"],
                              ascending=[True, True, True, False, True])
    key = ["dyad", "start", "initiator_side"]
    camp = known.groupby(key, sort=False).first().reset_index()
    extra = known.groupby(key, sort=False).agg(n_records=("incident_id", "size"), name=("name", " + ".join),
                                               concession=("concession", "max")).reset_index()
    camp = camp.drop(columns=["name", "concession"]).merge(extra, on=key)
    camp = camp[list(d.columns) + ["n_records"]].sort_values(["dyad", "start", "incident_id"])
    camp.to_csv(PROC / "dcid_campaigns.csv", index=False)
    merged = camp[camp["n_records"] > 1]
    print(f"DCID: {len(known)} incidents with a known initiator -> {len(camp)} campaigns "
          f"({len(merged)} campaigns absorb {int(merged['n_records'].sum())} records)")
    print(merged[["name", "start", "n_records", "severity"]].head(8).to_string(index=False))

    e = pd.read_csv(PROC / "eurepoc_incidents.csv", parse_dates=["date"])
    rows = []
    for name, dates, n in (("DCID", d["start"], len(d)), ("EuRepoC", e["date"], len(e))):
        rows.append({"dataset": name, "rows": n,
                     "first_of_month": (dates.dt.day == 1).mean(),
                     "first_of_january": ((dates.dt.day == 1) & (dates.dt.month == 1)).mean()})
    rows[0]["records_merged_into_campaigns"] = len(known) - len(camp)
    q = pd.DataFrame(rows)
    q.to_csv(ART / "data_quality.csv", index=False)
    print("\n", q.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
