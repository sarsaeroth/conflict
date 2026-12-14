"""Parse the MITRE ATT&CK STIX 2.1 enterprise bundle into:

  - actor_catalog.csv: one row per intrusion-set (threat group/actor) with
    mitre_id, canonical_name, aliases, parsed country attribution, motivation
    hint, attribution-confidence hint, description excerpt.
  - campaigns.csv: one row per ATT&CK campaign with linked actors.

Country attribution is parsed from the description text using a curated set
of nationality-adjective and country-name patterns. We do NOT guess for
groups whose description doesn't state attribution — those are coded as
'unattributed'. We also record an attribution_confidence hint based on
hedging language ('possibly', 'suspected', 'likely', etc.).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "attack_enterprise.json"
CAT = ROOT / "catalog"
CAT.mkdir(parents=True, exist_ok=True)


# Nationality adjective → ISO-like country code used in DCID-style work.
NAT_ADJ_TO_CC = {
    # Big 4
    "russian": "RU", "chinese": "CN", "iranian": "IR",
    "north korean": "KP", "dprk": "KP",
    # FVEY and Western
    "american": "US", "u.s.": "US", "us-": "US", "united states": "US", "us-based": "US",
    "british": "GB", "uk-": "GB", "united kingdom": "GB", "u.k.": "GB",
    "canadian": "CA", "australian": "AU", "new zealand": "NZ",
    "french": "FR", "german": "DE", "dutch": "NL", "italian": "IT",
    "spanish": "ES", "portuguese": "PT", "norwegian": "NO", "swedish": "SE",
    "danish": "DK", "swiss": "CH", "austrian": "AT", "belgian": "BE",
    # Middle East / Caucasus
    "israeli": "IL", "saudi": "SA", "saudi arabian": "SA", "emirati": "AE",
    "turkish": "TR", "lebanese": "LB", "jordanian": "JO", "egyptian": "EG",
    "syrian": "SY", "iraqi": "IQ", "qatari": "QA", "kuwaiti": "KW",
    "yemeni": "YE", "georgian": "GE", "azerbaijani": "AZ", "armenian": "AM",
    # South / SE / East Asia
    "indian": "IN", "pakistani": "PK", "bangladeshi": "BD", "sri lankan": "LK",
    "vietnamese": "VN", "thai": "TH", "malaysian": "MY", "indonesian": "ID",
    "singaporean": "SG", "filipino": "PH", "philippine": "PH",
    "south korean": "KR", "japanese": "JP", "taiwanese": "TW",
    # Latin America
    "mexican": "MX", "brazilian": "BR", "argentinian": "AR", "argentine": "AR",
    "venezuelan": "VE", "colombian": "CO", "cuban": "CU",
    # Africa
    "south african": "ZA", "nigerian": "NG", "egyptian": "EG", "moroccan": "MA",
    "tunisian": "TN", "ethiopian": "ET", "kenyan": "KE",
    # Other former Soviet
    "ukrainian": "UA", "belarusian": "BY", "kazakh": "KZ", "uzbek": "UZ",
}

# Country-name patterns (used in addition to adjectives). We match on
# specific phrases that strongly indicate attribution, not bare mentions.
ATTRIB_PHRASES = [
    # form: (regex, country_code)
    (r"\bbased in russia\b", "RU"), (r"\brussia-based\b", "RU"),
    (r"\bbased in china\b", "CN"), (r"\bchina-based\b", "CN"),
    (r"\bbased in iran\b", "IR"), (r"\biran-based\b", "IR"),
    (r"\bbased in (north korea|dprk)\b", "KP"), (r"\bnorth korea-based\b", "KP"),
    (r"\bbased in the united states\b", "US"), (r"\bu\.s\.-based\b", "US"),
    (r"\bbased in (the )?united kingdom\b", "GB"),
    (r"\bbased in israel\b", "IL"), (r"\bisrael-based\b", "IL"),
    (r"\bbased in vietnam\b", "VN"), (r"\bvietnam-based\b", "VN"),
    (r"\bbased in india\b", "IN"), (r"\bindia-based\b", "IN"),
    (r"\bbased in pakistan\b", "PK"), (r"\bpakistan-based\b", "PK"),
    (r"\bbased in turkey\b", "TR"), (r"\bturkey-based\b", "TR"),
    (r"\battributed to russia\b", "RU"), (r"\battributed to china\b", "CN"),
    (r"\battributed to iran\b", "IR"), (r"\battributed to (north korea|dprk)\b", "KP"),
    (r"\battributed to the united states\b", "US"),
    (r"\bsponsored by .*?(russia|russian)\b", "RU"),
    (r"\bsponsored by .*?(china|chinese)\b", "CN"),
    (r"\bsponsored by .*?(iran|iranian)\b", "IR"),
    (r"\bsponsored by .*?(north korea|dprk)\b", "KP"),
    # Service-name attributions (high confidence)
    (r"\bGRU\b|main intelligence directorate", "RU"),
    (r"\bFSB\b|federal security service", "RU"),
    (r"\bSVR\b|foreign intelligence service", "RU"),
    (r"\bMSS\b|ministry of state security", "CN"),
    (r"\bPLA Unit\b|people'?s liberation army", "CN"),
    (r"\bIRGC\b|islamic revolutionary guard", "IR"),
    (r"\bMOIS\b|ministry of intelligence (and security|of iran)", "IR"),
    (r"\b(RGB|reconnaissance general bureau)\b", "KP"),
    (r"\bbureau 121\b", "KP"),
    (r"\bunit 8200\b|israeli .*? intelligence", "IL"),
    (r"\bnsa\b|national security agency", "US"),
]

# Confidence hedge phrases that downgrade attribution.
HEDGE_PATTERNS = {
    "suspected": ["suspected", "alleged", "possibly", "may be", "likely", "appears to be"],
    "moderate": ["associated with", "believed to be", "linked to"],
}

MOTIV_PATTERNS = {
    "espionage": [r"\bespionage\b", r"\bintelligence collection\b", r"\bcyber espionage\b", r"\binformation theft\b"],
    "financial": [r"\bfinancial\b", r"\bcybercriminal\b", r"\bransomware\b", r"\bfinancially motivated\b"],
    "destructive": [r"\bdestructive\b", r"\bsabotage\b", r"\bwiper\b", r"\bdisruptive\b"],
    "hacktivist": [r"\bhacktivist\b", r"\bideologically\b"],
    "influence": [r"\binfluence operation\b", r"\bdisinformation\b", r"\binformation operation\b"],
}


ADJ_DESCRIPTORS = [
    "based", "sponsored", "aligned", "nexus", "attributed", "state",
    "government", "affiliated", "linked", "origin",
]
ADJ_NOUN_CONTEXTS = [
    "group", "threat", "actor", "state", "government", "intelligence",
    "cyber", "advanced persistent threat", "apt", "espionage",
    "sponsored", "operations", "operators", "hackers", "campaign",
]
ATTRIBUTION_PREPOSITIONAL = [
    "of {adj} origin", "of {adj} origins",
    "with {adj} origins", "with likely {adj} origins",
    "with ties to {adj}", "with {adj} ties",
    "linked to {country}", "linked to the {country} government",
    "attributed to {country}", "tied to {country}",
    "operating from {country}", "operating out of {country}",
]
# Service-name attributions (high confidence, country-specific).
SERVICE_PHRASES = {
    "RU": [r"\bGRU\b", r"\bFSB\b", r"\bSVR\b", r"main intelligence directorate",
            r"federal security service", r"foreign intelligence service"],
    "CN": [r"\bMSS\b", r"ministry of state security", r"\bPLA Unit\b",
            r"people'?s liberation army"],
    "IR": [r"\bIRGC\b", r"islamic revolutionary guard",
            r"\bMOIS\b", r"ministry of intelligence (and security|of iran)"],
    "KP": [r"\b(RGB|reconnaissance general bureau)\b", r"bureau 121",
            # "Democratic People's Republic of Korea (DPRK)-based" defeats the
            # adjective patterns and otherwise loses to a later "South Korean" target.
            r"democratic people'?s republic of korea", r"\bdprk\b"],
    "IL": [r"unit 8200", r"israeli .*? intelligence"],
    "US": [r"\bnsa\b", r"national security agency", r"\bcia\b", r"central intelligence agency",
            r"\bus cyber command\b"],
}

# Country-name forms (parallel to NAT_ADJ_TO_CC). Lowercased.
COUNTRY_NAME_TO_CC = {
    "russia": "RU", "china": "CN", "iran": "IR",
    "north korea": "KP", "dprk": "KP",
    "united states": "US",
    "united kingdom": "GB", "britain": "GB",
    "canada": "CA", "australia": "AU", "new zealand": "NZ",
    "france": "FR", "germany": "DE", "netherlands": "NL",
    "italy": "IT", "spain": "ES",
    "israel": "IL", "saudi arabia": "SA",
    "turkey": "TR", "lebanon": "LB", "jordan": "JO", "egypt": "EG",
    "syria": "SY", "iraq": "IQ",
    "india": "IN", "pakistan": "PK", "bangladesh": "BD",
    "vietnam": "VN", "thailand": "TH", "malaysia": "MY", "indonesia": "ID",
    "south korea": "KR", "japan": "JP", "taiwan": "TW",
    "mexico": "MX", "brazil": "BR", "argentina": "AR", "venezuela": "VE",
    "cuba": "CU",
    "south africa": "ZA", "nigeria": "NG", "morocco": "MA",
    "ukraine": "UA", "belarus": "BY", "kazakhstan": "KZ", "uzbekistan": "UZ",
    "georgia": "GE",
}

# Build a per-(form,cc) regex set once for parser perf.
_PARSER_PATTERNS: list[tuple[re.Pattern, str, int]] = []
nouns_pattern = "|".join(re.escape(n) for n in ADJ_NOUN_CONTEXTS)

for _adj, _cc in NAT_ADJ_TO_CC.items():
    a = re.escape(_adj)
    for desc in ADJ_DESCRIPTORS:
        _PARSER_PATTERNS.append((re.compile(rf"\b{a}-{desc}\b"), _cc, 3))
    _PARSER_PATTERNS.append((re.compile(rf"\b{a} ({nouns_pattern})\b"), _cc, 2))
    _PARSER_PATTERNS.append((re.compile(rf"\b(of|with|likely) {a} (origin|origins|ties|nexus)\b"), _cc, 3))
    _PARSER_PATTERNS.append((re.compile(rf"\battributed to {a} (actors|hackers|operators|groups|threats?|government)\b"), _cc, 4))
    _PARSER_PATTERNS.append((re.compile(rf"\b{a} state-sponsored\b"), _cc, 4))
    _PARSER_PATTERNS.append((re.compile(rf"\b{a} (intelligence services?|security services?|military intelligence)\b"), _cc, 4))

for _name, _cc in COUNTRY_NAME_TO_CC.items():
    n = re.escape(_name)
    for desc in ADJ_DESCRIPTORS:
        _PARSER_PATTERNS.append((re.compile(rf"\b{n}-{desc}\b"), _cc, 3))
    _PARSER_PATTERNS.append((re.compile(rf"\battributed to {n}\b"), _cc, 4))
    _PARSER_PATTERNS.append((re.compile(rf"\btied to {n}\b"), _cc, 3))
    _PARSER_PATTERNS.append((re.compile(rf"\blinked to {n}\b"), _cc, 3))
    _PARSER_PATTERNS.append((re.compile(rf"\boperating (from|out of) {n}\b"), _cc, 3))
    _PARSER_PATTERNS.append((re.compile(rf"\bbased in {n}\b"), _cc, 3))
    _PARSER_PATTERNS.append((re.compile(rf"\bsuspected {n}\b"), _cc, 3))
    _PARSER_PATTERNS.append((re.compile(rf"\b{n} (government|state|military|intelligence|government-sponsored|state-sponsored)\b"), _cc, 3))

# Service-name patterns
for _cc, _pats in SERVICE_PHRASES.items():
    for _p in _pats:
        _PARSER_PATTERNS.append((re.compile(_p, re.IGNORECASE), _cc, 4))


def parse_country(description: str) -> tuple[str, str, list[str]]:
    """Return (country_code, confidence, matched_patterns).

    Strategy: attribution lives in the opening sentence of the description.
    We find the EARLIEST match position for each country across all
    patterns, then return the country whose first match is earliest.
    Subsequent mentions (usually targets / citations) don't override.
    Falls back to score-based tie-breaking if positions are equal.
    """
    if not description:
        return ("ZZ", "unattributed", [])
    text = description.lower()
    snippet = text[:1200]

    earliest: dict[str, int] = {}
    scores: Counter = Counter()
    matched: list[str] = []
    for pat, cc, weight in _PARSER_PATTERNS:
        m = pat.search(snippet)
        if m:
            scores[cc] += weight
            matched.append(f"{cc}@{m.start()}:{pat.pattern[:30]}")
            if cc not in earliest or m.start() < earliest[cc]:
                earliest[cc] = m.start()

    if not earliest:
        return ("ZZ", "unattributed", [])
    # Pick country whose first mention is earliest, ties by score.
    cc = sorted(earliest.items(), key=lambda kv: (kv[1], -scores[kv[0]]))[0][0]

    confidence = "high"
    for phrase in HEDGE_PATTERNS["suspected"]:
        if phrase in snippet:
            confidence = "suspected"; break
    if confidence == "high":
        for phrase in HEDGE_PATTERNS["moderate"]:
            if phrase in snippet:
                confidence = "moderate"; break
    return (cc, confidence, matched)


def parse_motivation(description: str) -> list[str]:
    if not description:
        return []
    text = description.lower()
    out = []
    for k, pats in MOTIV_PATTERNS.items():
        for p in pats:
            if re.search(p, text):
                out.append(k)
                break
    return out


def extract_mitre_id(obj: dict) -> str:
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack":
            return ref.get("external_id", "")
    return ""


def main() -> None:
    with open(RAW) as f:
        bundle = json.load(f)
    objs = bundle["objects"]

    groups = [o for o in objs if o.get("type") == "intrusion-set" and not o.get("revoked")]
    print(f"intrusion-sets: {len(groups)} (after dropping revoked)")

    rows = []
    for g in groups:
        cc, conf, _ = parse_country(g.get("description", ""))
        motiv = parse_motivation(g.get("description", ""))
        rows.append({
            "mitre_id": extract_mitre_id(g),
            "canonical_name": g.get("name", ""),
            "aliases": "|".join(g.get("aliases", [])),
            "country_cc": cc,
            "attribution_confidence": conf,
            "motivation": "|".join(motiv) if motiv else "",
            "first_created": g.get("created", "")[:10],
            "last_modified": g.get("modified", "")[:10],
            "description_excerpt": (g.get("description", "") or "").split("\n\n")[0][:500].replace("\n", " "),
            "deprecated": g.get("x_mitre_deprecated", False),
        })

    df = pd.DataFrame(rows).sort_values("canonical_name").reset_index(drop=True)
    out = CAT / "actor_catalog_mitre.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out}\n")

    print("=== country attribution distribution ===")
    print(df["country_cc"].value_counts().to_string())
    print()
    print("=== attribution confidence ===")
    print(df["attribution_confidence"].value_counts().to_string())
    print()
    print("=== Big-4 actor counts (sanity) ===")
    for cc in ["RU", "CN", "IR", "KP", "US", "VN", "IN", "PK", "IL", "TR", "KR"]:
        n = (df["country_cc"] == cc).sum()
        print(f"  {cc}: {n}")
    print()
    print("=== motivation tags ===")
    motivs = Counter()
    for m in df["motivation"]:
        if m:
            for tag in m.split("|"):
                motivs[tag] += 1
        else:
            motivs["(none)"] += 1
    for m, n in motivs.most_common():
        print(f"  {m}: {n}")
    print()
    print("=== sample of unattributed groups (parser miss vs genuinely unattributed) ===")
    unattrib = df[df["country_cc"] == "ZZ"].head(10)
    for _, r in unattrib.iterrows():
        print(f"  [{r['mitre_id']}] {r['canonical_name']:<25}  {r['description_excerpt'][:120]}")

    # Campaigns
    campaigns = [o for o in objs if o.get("type") == "campaign" and not o.get("revoked")]
    rows_c = []
    for c in campaigns:
        rows_c.append({
            "mitre_id": extract_mitre_id(c),
            "name": c.get("name", ""),
            "aliases": "|".join(c.get("aliases", [])),
            "first_seen": c.get("first_seen", "")[:10],
            "last_seen": c.get("last_seen", "")[:10],
            "description_excerpt": (c.get("description", "") or "").split("\n\n")[0][:300].replace("\n", " "),
        })
    dfc = pd.DataFrame(rows_c).sort_values("first_seen").reset_index(drop=True)
    out_c = CAT / "campaigns_mitre.csv"
    dfc.to_csv(out_c, index=False)
    print(f"\nwrote {out_c}  ({len(dfc)} campaigns)")


if __name__ == "__main__":
    main()
