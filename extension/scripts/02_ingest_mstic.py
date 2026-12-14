"""Parse Microsoft MSTIC threat-actor naming JSON into a structured catalog.

Inputs:  extension/data/mstic_mapping.json
Outputs: extension/catalog/actor_catalog_mstic.csv

Family-name → country / category mapping per Microsoft's published
taxonomy (April 2023, https://aka.ms/threatactors).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "mstic_mapping.json"
CAT = ROOT / "catalog"


FAMILY_TO_CC = {
    "Typhoon": "CN",
    "Blizzard": "RU",
    "Sandstorm": "IR",
    "Sleet": "KP",
    "Rain": "LB",
    "Hail": "KR",
    "Dust": "TR",
    "Cyclone": "VN",
}
FAMILY_TO_CATEGORY = {
    "Tempest": "financial",
    "Tsunami": "private_sector",
    "Flood": "influence",
    "Storm": "emerging",  # Storm-####
}
# Origin strings to country codes (the JSON sometimes spells country names directly).
ORIGIN_TO_CC = {
    "china": "CN", "russia": "RU", "iran": "IR", "north korea": "KP",
    "lebanon": "LB", "south korea": "KR", "turkey": "TR", "vietnam": "VN",
    "united states": "US", "u.s.": "US", "usa": "US",
}


def family_of(name: str) -> str | None:
    """Extract the trailing weather-family word from an MSTIC name."""
    if not name:
        return None
    # "Storm-####" is special
    if name.lower().startswith("storm-"):
        return "Storm"
    parts = name.strip().split()
    if not parts:
        return None
    return parts[-1]


def origin_to_cc(origin: str) -> tuple[str, str]:
    """Return (cc, category) given the MSTIC Origin/Threat string.

    cc is a country code (or 'ZZ' if non-state). category is the actor
    type: 'nation-state', 'financial', 'private_sector', 'influence',
    'emerging', or 'other'.
    """
    if not origin:
        return ("ZZ", "other")
    o = origin.strip().lower()
    if o in ORIGIN_TO_CC:
        return (ORIGIN_TO_CC[o], "nation-state")
    if o == "financially motivated":
        return ("ZZ", "financial")
    if o == "private sector offensive actor" or o == "private sector":
        return ("ZZ", "private_sector")
    if o == "influence operations":
        return ("ZZ", "influence")
    if o == "groups in development":
        return ("ZZ", "emerging")
    # Fallback: search for any known country name as substring.
    for name, cc in ORIGIN_TO_CC.items():
        if name in o:
            return (cc, "nation-state")
    return ("ZZ", "other")


def main() -> None:
    with open(RAW) as f:
        data = json.load(f)

    rows = []
    for rec in data:
        name = rec.get("Threat actor name", "").strip()
        origin = rec.get("Origin/Threat", "").strip()
        aliases = rec.get("Other names", "").strip()
        family = family_of(name)
        cc, category = origin_to_cc(origin)
        # Cross-check with family mapping if origin parse was uncertain.
        if cc == "ZZ" and family in FAMILY_TO_CC:
            cc, category = FAMILY_TO_CC[family], "nation-state"
        rows.append({
            "mstic_name": name,
            "family": family,
            "country_cc": cc,
            "category": category,
            "origin_raw": origin,
            "aliases": aliases,
        })

    df = pd.DataFrame(rows).sort_values("mstic_name").reset_index(drop=True)
    out = CAT / "actor_catalog_mstic.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out}  ({len(df)} actors)")
    print()
    print("=== Family distribution ===")
    print(df["family"].value_counts().to_string())
    print()
    print("=== Country distribution ===")
    print(df["country_cc"].value_counts().to_string())
    print()
    print("=== Category ===")
    print(df["category"].value_counts().to_string())
    print()
    print("=== Big-4 + secondary counts ===")
    for cc in ["CN", "RU", "IR", "KP", "VN", "KR", "TR", "LB", "US"]:
        n = (df["country_cc"] == cc).sum()
        print(f"  {cc}: {n}")
    print()
    print("=== Sample state-attributed actors (first 15) ===")
    state = df[df["category"] == "nation-state"].head(15)
    for _, r in state.iterrows():
        al = r["aliases"][:80]
        print(f"  {r['mstic_name']:<25} {r['country_cc']}  aliases: {al}")


if __name__ == "__main__":
    main()
