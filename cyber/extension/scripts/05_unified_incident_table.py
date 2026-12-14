"""Merge DCID + MITRE campaigns + FVEY supplement into one unified incident
table with a consistent schema. MITRE-only campaigns need target-country
coding to form dyads; we mark these as 'target_unknown' for manual review.

Output:
  extension/catalog/incidents_unified.csv
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAT = ROOT / "catalog"
DCID_PROC = ROOT.parent / "data" / "processed"

# Map of DCID state names to ISO-style country codes used in the extension.
NAME_TO_CC = {
    "US": "US", "UK": "GB", "Canada": "CA", "Australia": "AU",
    "France": "FR", "Germany": "DE", "Netherlands": "NL", "Italy": "IT",
    "Poland": "PL", "Greece": "GR", "Russia": "RU", "Estonia": "EE",
    "Latvia": "LV", "Lithuania": "LT", "Ukraine": "UA", "Belarus": "BY",
    "Georgia": "GE", "Turkey": "TR", "Iran": "IR", "Iraq": "IQ",
    "Israel": "IL", "Saudi Arabia": "SA", "Bahrain": "BH", "Lebanon": "LB",
    "Syria": "SY", "Egypt": "EG", "Yemen": "YE", "China": "CN",
    "Taiwan": "TW", "Japan": "JP", "S Korea": "KR", "N Korea": "KP",
    "India": "IN", "Pakistan": "PK", "Vietnam": "VN", "Philippines": "PH",
    "Indonesia": "ID", "Malaysia": "MY", "Thailand": "TH",
    "Mexico": "MX", "Brazil": "BR",
}


def main() -> None:
    rows = []

    # 1) DCID incidents
    dcid = pd.read_csv(DCID_PROC / "dcid_v2_normalized.csv", parse_dates=["start", "end"])
    for _, r in dcid.iterrows():
        attacker_name = (
            r["state_a"] if r["initiator_side"] == "A"
            else r["state_b"] if r["initiator_side"] == "B"
            else None
        )
        target_name = (
            r["state_b"] if r["initiator_side"] == "A"
            else r["state_a"] if r["initiator_side"] == "B"
            else None
        )
        attacker_cc = NAME_TO_CC.get(attacker_name, "ZZ") if attacker_name else "ZZ"
        target_cc = NAME_TO_CC.get(target_name, "ZZ") if target_name else "ZZ"
        rows.append({
            "source": "DCID",
            "incident_id": f"dcid_{int(r['incident_id'])}",
            "name": r["name"],
            "year_first": int(r["start"].year) if pd.notna(r["start"]) else np.nan,
            "year_last": int(r["end"].year) if pd.notna(r["end"]) else np.nan,
            "attacker_cc": attacker_cc,
            "target_cc": target_cc,
            "dyad_directed": f"{attacker_cc}->{target_cc}",
            "severity": r["severity"],
            "category": (
                "espionage" if r["cyber_objective"] in (2, 3)
                else "coercive" if r["cyber_objective"] in (1, 4)
                else "unknown"
            ),
            "attribution_confidence": "high",  # DCID's coding standard
            "description_excerpt": "",
        })

    # 2) MITRE-only campaigns (not matched to any DCID incident)
    try:
        mitre_new = pd.read_csv(CAT / "campaigns_not_in_dcid.csv")
    except FileNotFoundError:
        mitre_new = pd.DataFrame()
    for _, r in mitre_new.iterrows():
        rows.append({
            "source": "MITRE_ext",
            "incident_id": f"mitre_{r['campaign_mitre_id']}",
            "name": r["campaign_name"],
            "year_first": int(r["year_first"]) if pd.notna(r["year_first"]) and str(r["year_first"]).isdigit() else np.nan,
            "year_last": np.nan,
            "attacker_cc": r["actor_country_cc"],
            "target_cc": "TARGET_UNKNOWN",
            "dyad_directed": f"{r['actor_country_cc']}->TARGET_UNKNOWN",
            "severity": np.nan,
            "category": "unknown",
            "attribution_confidence": "high",
            "description_excerpt": r.get("description_excerpt", ""),
        })

    # 3) FVEY supplement
    try:
        fvey = pd.read_csv(CAT / "actor_supplement_fvey_western.csv")
    except FileNotFoundError:
        fvey = pd.DataFrame()
    for _, r in fvey.iterrows():
        rows.append({
            "source": "FVEY_supp",
            "incident_id": f"fvey_{r['canonical_name'].replace(' ', '_').lower()}",
            "name": r["canonical_name"],
            "year_first": int(r["first_observed"]) if pd.notna(r["first_observed"]) else np.nan,
            "year_last": np.nan,
            "attacker_cc": r["country_cc"],
            "target_cc": "TARGET_UNKNOWN",
            "dyad_directed": f"{r['country_cc']}->TARGET_UNKNOWN",
            "severity": np.nan,
            "category": "unknown",
            "attribution_confidence": r["attribution_confidence"],
            "description_excerpt": r["notes"],
        })

    df = pd.DataFrame(rows)
    df = df.sort_values(["year_first", "name"], na_position="last").reset_index(drop=True)
    out = CAT / "incidents_unified.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out}  ({len(df)} incidents)")
    print()

    print("=== Source breakdown ===")
    print(df["source"].value_counts().to_string())
    print()
    print("=== Attacker country distribution (unified) ===")
    print(df["attacker_cc"].value_counts().head(20).to_string())
    print()
    print("=== Big-4 vs FVEY-supp vs other attacker counts ===")
    big4 = {"CN", "RU", "IR", "KP"}
    fvey = {"US", "GB", "FR", "ES", "CA", "AU", "NZ", "IL"}
    print(f"  Big 4:  {df['attacker_cc'].isin(big4).sum()}")
    print(f"  FVEY/Western:  {df['attacker_cc'].isin(fvey).sum()}")
    print(f"  Other state:  {(~df['attacker_cc'].isin(big4 | fvey | {'ZZ', 'TARGET_UNKNOWN'})).sum()}")
    print(f"  Unknown:  {(df['attacker_cc'] == 'ZZ').sum()}")
    print()
    print("=== Incidents per year (unified vs DCID-only) ===")
    yr = df.groupby(["year_first", "source"]).size().unstack(fill_value=0)
    yr["total"] = yr.sum(axis=1)
    print(yr.tail(15).to_string())


if __name__ == "__main__":
    main()
