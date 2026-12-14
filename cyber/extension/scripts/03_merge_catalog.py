"""Merge MITRE ATT&CK + MSTIC actor catalogs into a unified backbone.

Join strategy: build a normalized alias set per actor (lowercased, stripped),
then match MITRE groups to MSTIC actors when any alias is shared. Attribution
conflicts (rare) are flagged but not auto-resolved. Final catalog records
provenance per attribution.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CAT = ROOT / "catalog"


def normalize_alias(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^\w\s-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def alias_set(s: str, sep: str) -> set[str]:
    if not isinstance(s, str) or not s.strip():
        return set()
    parts = [p for p in (a.strip() for a in s.split(sep)) if p]
    return {normalize_alias(p) for p in parts}


def main() -> None:
    mitre = pd.read_csv(CAT / "actor_catalog_mitre.csv").fillna("")
    mstic = pd.read_csv(CAT / "actor_catalog_mstic.csv").fillna("")

    # Build alias sets including canonical names.
    mitre["alias_set"] = mitre.apply(
        lambda r: alias_set(r["aliases"], "|") | {normalize_alias(r["canonical_name"])},
        axis=1,
    )
    mstic["alias_set"] = mstic.apply(
        lambda r: alias_set(r["aliases"], ",") | {normalize_alias(r["mstic_name"])},
        axis=1,
    )

    # alias → every MSTIC actor carrying it. Vendors reuse one alias across
    # several split-out clusters (e.g. "velvet chollima" sits on three Sleets).
    mstic_alias_to_idx: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(mstic["alias_set"]):
        for a in sorted(s):
            if a:
                mstic_alias_to_idx[a].append(i)

    # Match MITRE → MSTIC. Deterministic: the MSTIC actor sharing the most
    # aliases wins; ties go to the one whose alias set contains the MITRE
    # canonical name, then to catalog order. A lone shared alias is rejected
    # when the two sides carry different known countries (e.g. "fireant" on
    # both Mustang Panda (CN) and Pink Sandstorm (IR)): one reused name is
    # weaker evidence than two vendors' attributions.
    matches: list[int | None] = []
    match_alias: list[str] = []
    for _, mr in mitre.iterrows():
        shared: dict[int, list[str]] = defaultdict(list)
        for a in sorted(mr["alias_set"]):
            for i in mstic_alias_to_idx.get(a, []):
                shared[i].append(a)
        canon = normalize_alias(mr["canonical_name"])
        candidates = []
        for i, al in shared.items():
            ms_cc = mstic.at[i, "country_cc"]
            cc_clash = (
                mr["country_cc"] not in ("ZZ", "")
                and ms_cc not in ("ZZ", "")
                and mr["country_cc"] != ms_cc
            )
            if len(al) == 1 and cc_clash:
                continue
            candidates.append((-len(al), canon not in mstic.at[i, "alias_set"], i))
        if candidates:
            found = min(candidates)[2]
            matches.append(found)
            match_alias.append(";".join(shared[found]))
        else:
            matches.append(None)
            match_alias.append("")
    mitre["mstic_idx"] = matches
    mitre["match_alias"] = match_alias

    matched_mitre = mitre[mitre["mstic_idx"].notna()].copy()
    unmatched_mitre = mitre[mitre["mstic_idx"].isna()].copy()
    matched_mstic_idx = set(matched_mitre["mstic_idx"].astype(int).tolist())
    unmatched_mstic = mstic[~mstic.index.isin(matched_mstic_idx)].copy()

    print(f"MITRE groups:               {len(mitre)}")
    print(f"MSTIC actors:               {len(mstic)}")
    print(f"  matched MITRE↔MSTIC:      {len(matched_mitre)}")
    print(f"  MITRE-only (no MSTIC):    {len(unmatched_mitre)}")
    print(f"  MSTIC-only (no MITRE):    {len(unmatched_mstic)}")
    print()

    # Build unified rows
    unified: list[dict] = []
    for _, mr in matched_mitre.iterrows():
        ms = mstic.iloc[int(mr["mstic_idx"])]
        mitre_cc = mr["country_cc"]
        mstic_cc = ms["country_cc"]
        # Resolve country: prefer high-confidence MITRE; otherwise MSTIC; else either.
        if mitre_cc not in ("ZZ", "") and mr["attribution_confidence"] == "high":
            cc = mitre_cc; cc_source = "mitre_high"
        elif mstic_cc not in ("ZZ", ""):
            cc = mstic_cc; cc_source = "mstic"
        elif mitre_cc not in ("ZZ", ""):
            cc = mitre_cc; cc_source = "mitre_" + mr["attribution_confidence"]
        else:
            cc = "ZZ"; cc_source = "unattributed"
        conflict = (
            mitre_cc not in ("ZZ", "")
            and mstic_cc not in ("ZZ", "")
            and mitre_cc != mstic_cc
        )
        unified.append({
            "country_cc": cc,
            "country_source": cc_source,
            "country_conflict": conflict,
            "country_mitre": mitre_cc,
            "country_mstic": mstic_cc,
            "mitre_id": mr["mitre_id"],
            "mitre_name": mr["canonical_name"],
            "mstic_name": ms["mstic_name"],
            "mstic_family": ms["family"],
            "category": ms["category"] if ms["category"] != "other" else "nation-state" if cc != "ZZ" else "other",
            "attribution_confidence_mitre": mr["attribution_confidence"],
            "motivation": mr["motivation"],
            "all_aliases": "|".join(sorted(mr["alias_set"] | ms["alias_set"])),
            "matched_via": mr["match_alias"],
        })

    for _, mr in unmatched_mitre.iterrows():
        unified.append({
            "country_cc": mr["country_cc"],
            "country_source": f"mitre_only_{mr['attribution_confidence']}",
            "country_conflict": False,
            "country_mitre": mr["country_cc"],
            "country_mstic": "",
            "mitre_id": mr["mitre_id"],
            "mitre_name": mr["canonical_name"],
            "mstic_name": "",
            "mstic_family": "",
            "category": "nation-state" if mr["country_cc"] != "ZZ" else "other",
            "attribution_confidence_mitre": mr["attribution_confidence"],
            "motivation": mr["motivation"],
            "all_aliases": "|".join(sorted(mr["alias_set"])),
            "matched_via": "",
        })

    for _, ms in unmatched_mstic.iterrows():
        unified.append({
            "country_cc": ms["country_cc"],
            "country_source": "mstic_only",
            "country_conflict": False,
            "country_mitre": "",
            "country_mstic": ms["country_cc"],
            "mitre_id": "",
            "mitre_name": "",
            "mstic_name": ms["mstic_name"],
            "mstic_family": ms["family"],
            "category": ms["category"],
            "attribution_confidence_mitre": "",
            "motivation": "",
            "all_aliases": "|".join(sorted(ms["alias_set"])),
            "matched_via": "",
        })

    uni = pd.DataFrame(unified)
    uni = uni.sort_values(["country_cc", "mitre_name", "mstic_name"]).reset_index(drop=True)
    uni.to_csv(CAT / "actor_catalog_unified.csv", index=False)
    print(f"wrote {CAT / 'actor_catalog_unified.csv'}  ({len(uni)} unified rows)")
    print()
    print("=== Unified country distribution ===")
    print(uni["country_cc"].value_counts().to_string())
    print()
    print("=== Source provenance ===")
    print(uni["country_source"].value_counts().to_string())
    print()
    print("=== Attribution conflicts (where MITRE and MSTIC disagree) ===")
    conflicts = uni[uni["country_conflict"]]
    if conflicts.empty:
        print("  none")
    else:
        for _, r in conflicts.iterrows():
            print(f"  {r['mitre_name']} / {r['mstic_name']}: MITRE={r['country_mitre']}, MSTIC={r['country_mstic']}")
    print()
    print("=== Distribution by region (rough) ===")
    big4 = {"CN", "RU", "IR", "KP"}
    fvey = {"US", "GB", "CA", "AU", "NZ"}
    other_state = uni[(uni["country_cc"] != "ZZ") & ~uni["country_cc"].isin(big4 | fvey)]
    print(f"  Big 4:        {uni['country_cc'].isin(big4).sum()}")
    print(f"  FVEY:         {uni['country_cc'].isin(fvey).sum()}")
    print(f"  Other state:  {len(other_state)}  ({sorted(other_state['country_cc'].unique().tolist())})")
    print(f"  Non-state / unattributed: {(uni['country_cc'] == 'ZZ').sum()}")


if __name__ == "__main__":
    main()
