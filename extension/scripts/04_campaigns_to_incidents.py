"""Build an initial incident-level extension table from MITRE ATT&CK campaigns.

Each MITRE 'campaign' STIX object represents a named operation with first/last
seen dates. Campaigns are linked to intrusion-sets via 'attributed-to'
relationships. We resolve each campaign to its attributed actor and lookup
that actor's country in the unified catalog.

Output: extension/catalog/campaigns_enriched.csv
  one row per campaign with actor name, country attribution, dates, sources

Also reports what's in MITRE but missing from DCID, to estimate extension value.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CAT = ROOT / "catalog"
DCID_PROC = ROOT.parent / "data" / "processed"


def load_bundle() -> dict:
    with open(DATA / "attack_enterprise.json") as f:
        return json.load(f)


def extract_mitre_id(obj: dict) -> str:
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack":
            return ref.get("external_id", "")
    return ""


def main() -> None:
    bundle = load_bundle()
    objs = bundle["objects"]
    by_id = {o["id"]: o for o in objs}

    campaigns = [o for o in objs if o.get("type") == "campaign" and not o.get("revoked")]
    intrusion_sets = [o for o in objs if o.get("type") == "intrusion-set" and not o.get("revoked")]
    intrusion_by_id = {o["id"]: o for o in intrusion_sets}

    # Build campaign → attributed-to → intrusion-set
    attributed: dict[str, list[str]] = defaultdict(list)  # campaign_id → [intrusion-set_id]
    for o in objs:
        if o.get("type") != "relationship":
            continue
        if o.get("relationship_type") != "attributed-to":
            continue
        src = o.get("source_ref", "")
        tgt = o.get("target_ref", "")
        if src.startswith("campaign--") and tgt.startswith("intrusion-set--"):
            attributed[src].append(tgt)

    # Load unified actor catalog for country lookup
    uni = pd.read_csv(CAT / "actor_catalog_unified.csv").fillna("")
    mitre_to_cc = dict(zip(uni["mitre_id"], uni["country_cc"]))
    mitre_to_name = dict(zip(uni["mitre_id"], uni["mitre_name"]))

    rows = []
    for c in campaigns:
        c_mitre_id = extract_mitre_id(c)
        actor_ids = attributed.get(c["id"], [])
        actor_names = []
        actor_ccs = []
        for aid in actor_ids:
            actor_obj = intrusion_by_id.get(aid)
            if not actor_obj:
                continue
            a_mitre_id = extract_mitre_id(actor_obj)
            actor_names.append(actor_obj.get("name", ""))
            actor_ccs.append(mitre_to_cc.get(a_mitre_id, "ZZ"))
        # Primary country = first attributed actor's country
        primary_cc = actor_ccs[0] if actor_ccs else "ZZ"
        rows.append({
            "campaign_mitre_id": c_mitre_id,
            "campaign_name": c.get("name", ""),
            "aliases": "|".join(c.get("aliases", [])),
            "first_seen": (c.get("first_seen") or "")[:10],
            "last_seen": (c.get("last_seen") or "")[:10],
            "year_first": (c.get("first_seen") or "")[:4],
            "actor_country_cc": primary_cc,
            "attributed_actors": "|".join(actor_names),
            "n_attributed_actors": len(actor_names),
            "description_excerpt": (c.get("description", "") or "").split("\n\n")[0][:300].replace("\n", " "),
        })

    df = pd.DataFrame(rows).sort_values("first_seen").reset_index(drop=True)
    out = CAT / "campaigns_enriched.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out}  ({len(df)} campaigns)")
    print()

    print("=== Country attribution of MITRE campaigns ===")
    print(df["actor_country_cc"].value_counts().to_string())
    print()
    print("=== Campaigns by year (first_seen) ===")
    print(df["year_first"].value_counts().sort_index().to_string())
    print()

    # Compare to DCID coverage
    try:
        dcid = pd.read_csv(DCID_PROC / "dcid_v2_normalized.csv")
    except FileNotFoundError:
        print("DCID processed CSV not found — skipping coverage comparison")
        return

    dcid_names = set(dcid["name"].astype(str).str.lower().str.strip())
    dcid_norm = {n.strip("\"' ") for n in dcid_names}

    matches = []
    for _, r in df.iterrows():
        candidates = {r["campaign_name"].lower().strip()}
        for a in (r["aliases"] or "").split("|"):
            if a:
                candidates.add(a.lower().strip())
        hit = None
        for c in candidates:
            for d in dcid_norm:
                if c and (c in d or d in c) and abs(len(c) - len(d)) < 15:
                    hit = d
                    break
            if hit:
                break
        matches.append(hit)
    df["dcid_match"] = matches
    in_dcid = df[df["dcid_match"].notna()]
    new_in_extension = df[df["dcid_match"].isna()]

    print(f"=== DCID coverage of MITRE campaigns ===")
    print(f"  MITRE campaigns matched to a DCID incident name: {len(in_dcid)} / {len(df)}")
    print(f"  MITRE campaigns NOT in DCID (extension adds these): {len(new_in_extension)}")
    print()
    print("=== Campaigns NEW in extension (not matched in DCID) ===")
    cols = ["campaign_name", "year_first", "actor_country_cc", "attributed_actors"]
    print(new_in_extension[cols].to_string(index=False))
    new_in_extension.to_csv(CAT / "campaigns_not_in_dcid.csv", index=False)
    print()
    print(f"wrote {CAT / 'campaigns_not_in_dcid.csv'}")


if __name__ == "__main__":
    main()
