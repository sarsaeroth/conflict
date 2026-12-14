# Cyber-conflict extension dataset

State of artifacts as of May 2026. The goal of this extension is to address two methodological problems with stock DCID v2.0:

1. **DCID's espionage coverage is filtered** by its scholarly sourcing rules — vendor-attributed campaigns that never reach open academic visibility are excluded, and Western/FVEY actors are systematically under-represented.
2. **DCID's data-collection cutoff is around end-of-2020.** Major post-2020 campaigns (SolarWinds, Volt Typhoon, 2022 Ukraine electric power attack, 3CX, APT28 Nearest Neighbor) are missing.

## Layout

```
extension/
├── data/                          raw source files
│   ├── attack_enterprise.json     MITRE ATT&CK STIX 2.1 enterprise bundle
│   └── mstic_mapping.json         Microsoft MSTIC weather-naming JSON
├── scripts/
│   ├── 01_ingest_mitre_attack.py  parse intrusion-sets + campaigns from STIX
│   ├── 02_ingest_mstic.py         parse MSTIC actor catalog
│   ├── 03_merge_catalog.py        cross-vendor alias matching → unified actors
│   ├── 04_campaigns_to_incidents.py  MITRE campaigns + DCID coverage compare
│   ├── 05_unified_incident_table.py  DCID + MITRE_ext + FVEY_supp merge
│   ├── 06_code_targets.py         target-country parser for non-DCID rows
│   └── 07_unified_visibility.py   visibility-curve + flip-check analysis
└── catalog/
    ├── actor_catalog_mitre.csv          183 intrusion-sets, 84 attributed
    ├── actor_catalog_mstic.csv          160 actors, 102 nation-state
    ├── actor_catalog_unified.csv        270 unified rows, 137 state-attributed
    ├── actor_supplement_fvey_western.csv  9 hand-curated FVEY actors w/ citations
    ├── campaigns_mitre.csv              56 MITRE campaign objects
    ├── campaigns_enriched.csv           campaigns + attributed actor country
    ├── campaigns_not_in_dcid.csv        54 campaigns absent from DCID
    └── incidents_unified.csv            **496 incidents — primary output**
```

## Incident table schema

`incidents_unified.csv` columns:

- `source` — one of `DCID`, `MITRE_ext`, `FVEY_supp`
- `incident_id` — `dcid_{n}`, `mitre_{C00xx}`, or `fvey_{name}`
- `name`, `year_first`, `year_last`
- `attacker_cc`, `target_cc` — ISO-style country codes; `TARGET_UNKNOWN` where un-parseable; `ZZ` for un-attributed
- `target_cc_all` — pipe-separated list when multiple targets named
- `dyad_directed` — `{attacker_cc}->{target_cc}`
- `severity` (DCID only, 0–10), `category` (espionage / coercive / unknown)
- `attribution_confidence` (high / moderate / suspected)
- `description_excerpt`

## Substantive findings during construction

1. **FVEY undercount**: Both MITRE and MSTIC entirely omit Longhorn/Lambert (CIA), Equation Group (NSA), Animal Farm (DGSE), Careto, and Regin. Public vendor catalogs are structurally biased toward attributing "enemies" (CN/RU/IR/KP) rather than "friends." The FVEY supplement adds 9 cases with citation sources but is not exhaustive — Israeli, Korean, Japanese, and additional French/UK cases remain.

2. **The extension changes substantive findings.** On DCID-only data, 5 of 10 top directed dyads showed statistically significant rising share over time (visibility-adjusted, LOO denominator): RU→US, KP→KR, RU→UA, IR→US, KP→US. When the extension is added, *all five become non-significant*. CN→US stays flat in both. The DCID-only escalation signals were partly artifacts of DCID's coverage cutoff at end-of-2020.

3. **Coverage gap is concentrated in 2021–2025**: DCID has 1 incident across 5 years; MITRE adds 32. Pre-2020, MITRE adds 1–3 per year. The extension's value is dominantly about catching post-2020 activity.

## Known limitations

- 27 of 63 non-DCID rows have `target_cc=ZZ` (target unparseable from description). Largely the `Cxxxx` cluster-named MITRE campaigns with sparse prose.
- MITRE↔MSTIC alias matching (`03_merge_catalog.py`) picks the MSTIC actor sharing the most aliases and rejects a single shared alias when the two vendors name different countries. The two earlier false conflicts are resolved: Mustang Panda matched Pink Sandstorm on the reused name "FireAnt" (now Twill Typhoon), and Kimsuky was mis-parsed as KR from its "South Korean" targets (now KP, Emerald Sleet). No conflicts remain; incident table unchanged.
- No GTIG (Google Threat Intelligence Group) blog mining yet — would substantially expand espionage coverage for 2014+.
- No CrowdStrike Adversary Universe ingestion — public actor names exist but campaign-level detail is paywalled.
- Severity is DCID-only. Extension incidents have no comparable severity coding.
- Attacker_cc uses ISO codes but DCID source rows use parsed initiator side; for 67 DCID incidents the initiator was a third party not matching either dyad member.

## Reproducing

```bash
.venv/bin/python cyber/extension/scripts/01_ingest_mitre_attack.py
.venv/bin/python cyber/extension/scripts/02_ingest_mstic.py
.venv/bin/python cyber/extension/scripts/03_merge_catalog.py
.venv/bin/python cyber/extension/scripts/04_campaigns_to_incidents.py
.venv/bin/python cyber/extension/scripts/05_unified_incident_table.py
.venv/bin/python cyber/extension/scripts/06_code_targets.py
.venv/bin/python cyber/extension/scripts/07_unified_visibility.py
```

Run from the repository root. Scripts assume the venv at `.venv` and DCID v2.0 already normalized at `cyber/data/processed/dcid_v2_normalized.csv` (run `cyber/scripts/01_load_inspect.py` first). `data/attack_enterprise.json` is git-ignored; see `CLAUDE.md` for the download URL.
