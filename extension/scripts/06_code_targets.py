"""Parse target countries for MITRE-only campaigns and FVEY supplement.

Strategy: regex over campaign descriptions in the STIX bundle. Look for
country mentions in target context phrases ('targeted', 'against', 'in',
'victims in'). Record primary (first-mentioned) target and a list of
additional targets. Flag campaigns with no parseable target.

For the FVEY supplement, hand-code targets from the public reporting
references already in the supplement notes.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CAT = ROOT / "catalog"
DATA = ROOT / "data"


# Country names that appear in MITRE prose, mapped to ISO codes.
TARGET_NAMES = {
    "united states": "US", "u.s.": "US", "us": "US", "americans": "US",
    "united kingdom": "GB", "u.k.": "GB", "british": "GB", "england": "GB",
    "canada": "CA", "australia": "AU", "new zealand": "NZ",
    "france": "FR", "germany": "DE", "netherlands": "NL", "italy": "IT",
    "spain": "ES", "poland": "PL", "ukraine": "UA", "ukrainian": "UA",
    "belarus": "BY", "russia": "RU", "russian": "RU",
    "estonia": "EE", "latvia": "LV", "lithuania": "LT",
    "georgia": "GE", "armenia": "AM", "azerbaijan": "AZ",
    "moldova": "MD", "kazakhstan": "KZ", "uzbekistan": "UZ",
    "kyrgyzstan": "KG", "turkmenistan": "TM",
    "iran": "IR", "iranian": "IR", "iraq": "IQ", "syria": "SY",
    "israel": "IL", "israeli": "IL", "lebanon": "LB", "jordan": "JO",
    "saudi arabia": "SA", "bahrain": "BH", "qatar": "QA", "kuwait": "KW",
    "united arab emirates": "AE", "uae": "AE", "egypt": "EG",
    "yemen": "YE", "turkey": "TR", "turkish": "TR",
    "china": "CN", "taiwan": "TW", "hong kong": "HK", "japan": "JP",
    "south korea": "KR", "korean": "KR", "north korea": "KP", "dprk": "KP",
    "india": "IN", "pakistan": "PK", "bangladesh": "BD", "sri lanka": "LK",
    "vietnam": "VN", "thailand": "TH", "malaysia": "MY", "indonesia": "ID",
    "singapore": "SG", "philippines": "PH", "cambodia": "KH", "laos": "LA",
    "myanmar": "MM", "burma": "MM",
    "mexico": "MX", "brazil": "BR", "argentina": "AR", "colombia": "CO",
    "venezuela": "VE", "chile": "CL", "peru": "PE", "ecuador": "EC",
    "south africa": "ZA", "nigeria": "NG", "kenya": "KE", "ethiopia": "ET",
    "morocco": "MA", "tunisia": "TN", "algeria": "DZ", "libya": "LY",
    "sudan": "SD",
    # Sectoral/regional fallbacks
    "european": "EU", "europe": "EU", "western": "WEST",
    "middle east": "MENA", "asia-pacific": "APAC", "southeast asia": "SEASIA",
    "africa": "AFRICA", "latin america": "LATAM",
    "nato": "NATO",
}

TARGET_CONTEXT = [
    r"targeted? ",
    r"targeting ",
    r"against ",
    r"victims (in|across|throughout) ",
    r"focused on ",
    r"organizations? (in|across|throughout) ",
    r"entities (in|across|throughout) ",
    r"based (in|on) (the )?(territory of )?",
    r"operations? (in|across|throughout|against) ",
]


def parse_targets(description: str) -> tuple[str, list[str]]:
    """Return (primary_target_cc, all_target_ccs_list)."""
    if not description:
        return ("ZZ", [])
    text = description.lower()

    # Find all (position, country_code) occurrences within target contexts.
    hits: list[tuple[int, str]] = []
    for name, cc in TARGET_NAMES.items():
        # Look for context phrase followed by country name within 80 chars.
        for ctx in TARGET_CONTEXT:
            pattern = re.compile(rf"{ctx}([^.]{{0,80}}?)\b{re.escape(name)}\b")
            for m in pattern.finditer(text):
                hits.append((m.start(), cc))
        # Also pick up bare "{adjective} {target_noun}" forms.
        pattern2 = re.compile(rf"\b{re.escape(name)} (electric utility|government|critical infrastructure|telecommunications|companies|firms|infrastructure|targets|targets?|victims)\b")
        for m in pattern2.finditer(text):
            hits.append((m.start(), cc))

    if not hits:
        return ("ZZ", [])
    hits.sort()
    seen: list[str] = []
    for _, cc in hits:
        if cc not in seen:
            seen.append(cc)
    return (seen[0], seen)


# Hand-coded targets for the FVEY supplement (from the public reporting
# citation in each supplement row).
FVEY_TARGETS = {
    "Equation Group": ("IR", ["IR", "RU", "CN", "PK", "AF", "GLOBAL"]),
    "Longhorn": ("GLOBAL", ["GLOBAL"]),  # Vault 7 docs imply global reach; specific dyads vary
    "Slingshot": ("MENA", ["YE", "LY", "SY", "AF", "IQ"]),  # ISIS-targeting per Kaspersky
    "Animal Farm": ("DZ", ["DZ", "TN", "EG", "LY", "SY", "IR"]),  # French targets per Snowden docs
    "Careto": ("ES", ["ES", "MA", "GLOBAL"]),  # Spain-aligned interests
    "Regin": ("BE", ["BE", "EU", "RU", "IR"]),  # Belgacom (BE GCHQ), EU institutions
    "Stuxnet operators": ("IR", ["IR"]),
    "GossipGirl": ("MENA", ["IR", "GLOBAL"]),  # Supra-cluster, multiple targets
    "Project Sauron": ("GLOBAL", ["RU", "CN", "IR", "BE", "SE", "RW"]),
}


def main() -> None:
    with open(DATA / "attack_enterprise.json") as f:
        bundle = json.load(f)
    camps = {c.get("name", ""): c for c in bundle["objects"]
              if c.get("type") == "campaign" and not c.get("revoked")}

    unified = pd.read_csv(CAT / "incidents_unified.csv").fillna("")
    print(f"loaded {len(unified)} unified incidents")

    updated_primary = []
    updated_all = []
    for _, r in unified.iterrows():
        if r["source"] == "DCID":
            updated_primary.append(r["target_cc"])
            updated_all.append(r["target_cc"])
            continue
        if r["source"] == "MITRE_ext":
            campaign_obj = camps.get(r["name"])
            desc = (campaign_obj or {}).get("description", "")
            primary, all_tgts = parse_targets(desc)
            updated_primary.append(primary)
            updated_all.append("|".join(all_tgts) if all_tgts else "")
            continue
        if r["source"] == "FVEY_supp":
            ft = FVEY_TARGETS.get(r["name"], ("ZZ", []))
            updated_primary.append(ft[0])
            updated_all.append("|".join(ft[1]))
            continue
        updated_primary.append("ZZ")
        updated_all.append("")

    unified["target_cc"] = updated_primary
    unified["target_cc_all"] = updated_all
    unified["dyad_directed"] = unified["attacker_cc"] + "->" + unified["target_cc"]

    out = CAT / "incidents_unified.csv"
    unified.to_csv(out, index=False)
    print(f"wrote {out}")

    # Diagnostics
    print("\n=== target_cc distribution (non-DCID rows only) ===")
    ext = unified[unified["source"] != "DCID"]
    print(ext["target_cc"].value_counts().head(20).to_string())

    unparsed = ext[ext["target_cc"] == "ZZ"]
    print(f"\n=== unparsed (target_cc='ZZ'): {len(unparsed)} rows ===")
    for _, r in unparsed.iterrows():
        print(f"  [{r['source']:<10}] {r['name']}  attacker={r['attacker_cc']}")
    print()
    print("=== unified directed dyads (top 20) ===")
    print(unified["dyad_directed"].value_counts().head(20).to_string())


if __name__ == "__main__":
    main()
