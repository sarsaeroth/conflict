"""Sabotage step 14: one table of deniable acts across senders.

Joins our own hand-compiled lists for seven senders (data/raw/handcoded_senders/*.csv,
acts from 2010; see SOURCE.txt and BRIEF.md there) to the Russian acts already coded from
the Leiden list (data/processed/incidents.csv, rows that are in scope and clean), under one
inclusion rule and the same four tiers.

Adds, per act:
- flags from handcoded_senders/flags.csv: `weak_link` (state direction doubtful),
  `not_another_state`, and `campaign` (acts sharing one attribution);
- `targets_claim_only`: the row rests on the target state's own announcement (notes begin
  "Target's claim only");
- `usable`: not weak, not a non-state target, attributed by some official body or court
  (of any state) and not by media alone;
- `named_by_target`: the state that was hit itself linked the act to the sender STATE, as
  fact or suspicion (handcoded_senders/attribution_source.csv, coded row by row from the
  lists' own text). A third state's accusation, or the target blaming only a group, a
  vessel or individuals, does not count. `named_by` keeps the detail. Being named by the
  target is an outcome, not a condition for being in the sample;
- `unit`: the campaign id for clustered acts, else the event id. Tests of answering count
  each unit once;
- `official`, `arrests`, `outward_response` (an expulsion, sanctions or another dated step
  aimed at the sender) and days from the act to each.

THE SENDER LISTS ARE PROVISIONAL. Their coders put them at roughly half to two thirds
complete, and no independent re-check has been made. This step prints descriptive counts
only; no test is run on them until that check is done.

Writes data/processed/acts_all_senders.csv, artifacts/senders_summary.csv and
senders_by_tier.csv.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw" / "handcoded_senders", ROOT / "data" / "processed", ROOT / "artifacts"
SENDERS = ["belarus", "china", "india", "iran", "israel", "north_korea", "pakistan"]
DATES = ["incident_date", "public_date", "first_official_attribution_date", "arrest_date", "charge_or_trial_date", "conviction_date", "expulsion_date", "sanctions_date", "other_response_date"]
KEEP = ["event_id", "sender", "target_state", "incident_date", "incident_date_precision", "tier", "act_type", "target_type", "foiled", "conflict_context", "sender_acknowledged",
        "public_date", "first_official_attribution_date", "attributed_by", "attribution_level", "arrest_date", "arrests_n", "charge_or_trial_date", "conviction_date",
        "expulsion_date", "sanctions_date", "other_response", "other_response_date", "target_played_down", "damage", "casualties", "perpetrator_type", "confidence", "notes"]


def senders() -> pd.DataFrame:
    d = pd.concat([pd.read_csv(RAW / f"{s}.csv", dtype=str) for s in SENDERS], ignore_index=True)
    return d[KEEP]


def russia() -> pd.DataFrame:
    r = pd.read_csv(PROC / "incidents.csv", dtype=str)
    r = r[(r["in_scope"] == "True") & (r["clean"] == "True")].copy()
    r["event_id"], r["sender"], r["target_state"] = "RUS-" + r["event_id"].str.zfill(3), "Russia", r["places"]
    r["act_type"], r["target_type"], r["foiled"], r["conflict_context"], r["sender_acknowledged"], r["target_played_down"] = r["category"], "", "", "none", "no", "unknown"
    return r.reindex(columns=KEEP)


def main() -> None:
    d = pd.concat([russia(), senders()], ignore_index=True)
    f = pd.read_csv(RAW / "flags.csv", comment="#", dtype=str)
    d["weak_link"] = d["event_id"].isin(f.loc[f["flag"] == "weak_link", "event_id"])
    d["not_another_state"] = d["event_id"].isin(f.loc[f["flag"] == "not_another_state", "event_id"])
    camp = f[f["flag"] == "campaign"].set_index("event_id")["campaign"]
    d["campaign"] = d["event_id"].map(camp)
    d["unit"] = d["campaign"].fillna(d["event_id"])
    d["targets_claim_only"] = d["notes"].fillna("").str.startswith("Target's claim only")
    for c in DATES:
        d[c] = pd.to_datetime(d[c], format="%Y-%m-%d", errors="coerce")
    d["dated_to_day"] = d["incident_date_precision"].eq("day") & d["incident_date"].notna()
    a = pd.read_csv(RAW / "attribution_source.csv", dtype=str).set_index("event_id")
    d["named_by"] = d["event_id"].map(a["attributed_by_whom"])
    d["target_position"] = d["event_id"].map(a["target_named_sender_state"])
    d["target_attribution_date"] = pd.to_datetime(d["event_id"].map(a["target_attribution_date"]), format="%Y-%m-%d", errors="coerce")
    d["official"] = d["attribution_level"].isin(["official_definite", "official_suspected", "court"])
    d["usable"] = ~d["weak_link"] & ~d["not_another_state"] & d["official"] & ~d["targets_claim_only"]
    d["arrests"] = d["arrest_date"].notna() | (pd.to_numeric(d["arrests_n"], errors="coerce") > 0)
    d["outward_response"] = d[["expulsion_date", "sanctions_date", "other_response_date"]].notna().any(axis=1) | d["other_response"].fillna("").str.strip().ne("")
    d["played_down"] = d["target_played_down"].eq("yes")
    rus = d["sender"] == "Russia"                             # the Russian coding recorded attribution by a European state, i.e. the target side
    d.loc[rus, "target_position"] = d.loc[rus, "official"].map({True: "yes", False: "no"})
    d.loc[rus, "named_by"] = d.loc[rus, "official"].map({True: "target", False: "none"})
    d.loc[rus, "target_attribution_date"] = d.loc[rus, "first_official_attribution_date"]
    d["named_by_target"] = d["target_position"].eq("yes")
    d["days_to_attribution"] = (d["target_attribution_date"] - d["incident_date"]).dt.days.where(d["dated_to_day"])
    d["year"] = d["incident_date"].dt.year
    d = d.sort_values(["sender", "incident_date", "event_id"]).reset_index(drop=True)
    d.drop(columns=["notes"]).to_csv(PROC / "acts_all_senders.csv", index=False)

    u = d[d["usable"]].drop_duplicates("unit")
    s = d.groupby("sender").agg(rows=("event_id", "size"), usable_rows=("usable", "sum"), first_year=("year", "min"), last_year=("year", "max")).join(
        u.groupby("sender").agg(units=("unit", "size"), named_by_target=("named_by_target", "mean"),
                                third_state_only=("named_by", lambda x: (x == "third_state").mean()), dated_to_day=("dated_to_day", "mean"), arrests=("arrests", "mean"), outward_response=("outward_response", "mean"),
                                played_down=("played_down", "mean"), later_admitted=("sender_acknowledged", lambda x: (x == "later_admitted").mean()),
                                in_armed_conflict=("conflict_context", lambda x: (x != "none").mean()), median_days_to_attribution=("days_to_attribution", "median")))
    s.reset_index().to_csv(ART / "senders_summary.csv", index=False)
    t = u.groupby(["sender", "tier"]).size().unstack(fill_value=0)
    t.reset_index().to_csv(ART / "senders_by_tier.csv", index=False)
    print("PROVISIONAL: descriptive counts only (lists about half to two thirds complete, not independently re-checked)\n")
    print(s.round(2).to_string())
    print("\nUsable units by tier:\n" + t.to_string())
    print("""
Caveats
- Coverage: seven lists compiled in days from open sources under a rationed search budget;
  the Russian rows come from a published list coded differently (2022-2025, Europe only).
  Differences between senders partly reflect what is reported and searchable in English.
- Coding: 'usable' needs an official attribution, which itself depends on the target
  state's willingness to name the sender; blanks in response fields mean not found.
- Unobservable: acts never detected or never reported, and responses made in private.""")


if __name__ == "__main__":
    main()
