"""Markets step 03: one table of finished yes/no contracts, coded by kind of event.

Reads the two snapshots from steps 01 and 02 and writes one row per contract. The kind of
event is assigned by rules on the wording of the question (below), not by hand, so it has
errors in both directions; `audit_sample.csv` is a fixed random draw of in-scope and
out-of-scope contracts to check the rules against. Read by eye on 2026-12-14: 59 of 60
in-scope contracts were about fighting, and 2 of 60 out-of-scope ones should have been in
(North Korean tests, since added to the rules).

In scope: questions about fighting between or inside states (a truce or peace deal, a strike
or attack, an invasion or ground operation, territory changing hands, a nuclear or missile
test, a waterway closed or disrupted). Kept but marked as a separate group: leaders leaving
office and coups, for the wider question of which political events markets can forecast.
Out of scope: everything else under the same tags (elections, what a politician will say,
meetings, prices).

Thin contracts are kept in the table and flagged: `traded` is true at 10,000 or more in
volume (US dollars on Polymarket; contracts, each paying at most a dollar, on Kalshi).

Writes data/processed/contracts.csv, artifacts/contracts_by_kind.csv, artifacts/audit_sample.csv.
"""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "artifacts"
MIN_VOLUME = 10_000

# First match wins, so order matters. Each pattern is matched against the question text.
NOT_CONFLICT = re.compile(
    r"\b(say|says|said|mention\w*|tweet\w*|post\w*|handshake|election\w*|elected|vote\w*|seats?|primary|nominee|nominat\w*|"
    r"miss universe|nobel|inflation|interest rates?|gdp|tsa|box office|strike ends|union|actors|writers|auto workers|"
    r"hunger strike|lightning|baseball|strikeouts?|ambassador|visit\w*|meet\w*|call with|talk to|speak\w*|approval|poll\w*|"
    r"tariffs?|price of|close above|hit \$|bitcoin|recession|pardon\w*|impeach\w*|indict\w*|sentence\w*|extradit\w*)\b", re.I)
KINDS = [
    ("waterway", re.compile(r"\b(strait|hormuz|bab el-mandeb|suez|blockade\w*|transit calls?|ships? transit|red sea shipping)\b", re.I)),
    ("truce or peace deal", re.compile(r"\b(ceasefire|cease-fire|truce|armistice|peace (deal|agreement|treaty|plan)|end of (the )?war|war (to )?end\w*|"
                                       r"hostage (deal|release)|hostages? released|normaliz\w+)\b", re.I)),
    ("nuclear or missile test", re.compile(r"\b(nuclear (test|weapon|detonat\w*|bomb)|missile test|missile launch|test/launch|north korea tests?|icbm|enrich\w*)\b", re.I)),
    ("territory", re.compile(r"\b(captur\w*|recaptur\w*|re-enter\w*|seiz\w*|annex\w*|take control|control of|controls?\b.*\bby\b|"
                             r"liberat\w*|withdraw\w*|pull out|occup\w*|under \w+ control|(russia|ukraine|israel|idf) enters?)\b", re.I)),
    ("invasion or ground operation", re.compile(r"\b(invad\w*|invasion|ground (offensive|operation|invasion|troops|incursion)|incursion|"
                                                r"troops (in|into|to)|send troops|boots on the ground|military (action|operations?|intervention|clash|engagement)|anti-cartel operation|"
                                                r"declare\w* war|war (with|on|against|between)|at war|go to war|clash\w*|engage\w* in (direct )?conflict)\b", re.I)),
    ("strike or attack", re.compile(r"\b(strikes?|airstrikes?|struck|attacks?|attacked|bomb\w*|missiles?|drones?|shell\w*|shoot down|shot down|"
                                    r"assassinat\w*|kill\w*|sink\w*|sunk|retaliat\w*|military response|targets? shipping)\b", re.I)),
]
LEADER = re.compile(r"\b(out as|out by|out before|out in\b|leader out|leave office|leaves office|resign\w*|removed|ousted|overthrow\w*|"
                    r"coup|regime (fall|change|collapse)|step down|steps down|cease to be)\b", re.I)


def kind_of(question: str) -> str:
    if re.search(r"\bunder \w+ control\b", question, re.I):
        return "territory"
    if LEADER.search(question) and not re.search(r"\b(fed chair|ceo|coach|manager|speaker)\b", question, re.I):
        return "leader exit or coup"
    if NOT_CONFLICT.search(question):
        return "other"
    for name, pattern in KINDS:
        if pattern.search(question):
            return name
    return "other"


def polymarket() -> list[dict]:
    rows = []
    for e in json.load(gzip.open(RAW / "polymarket" / "events_closed.json.gz", "rt")):
        for m in e.get("markets", []):
            if m.get("outcomes") != '["Yes", "No"]':
                continue
            prices = json.loads(m.get("outcomePrices") or "[]")
            yes = {("1", "0"): 1.0, ("0", "1"): 0.0}.get(tuple(prices), np.nan)
            tokens = json.loads(m.get("clobTokenIds") or "[]")
            rows.append({"exchange": "Polymarket", "contract_id": str(m["id"]), "event_id": str(e["id"]), "event_title": e.get("title"),
                         "question": " ".join((m.get("question") or "").split()), "opened": (m.get("startDate") or m.get("createdAt") or "")[:10],
                         "deadline": (m.get("endDate") or "")[:10], "closed": (m.get("closedTime") or "")[:10], "resolved_yes": yes,
                         "volume": float(m.get("volumeNum") or 0), "price_key": tokens[0] if tokens else None})
    return rows


def kalshi() -> list[dict]:
    rows = []
    for m in json.load(gzip.open(RAW / "kalshi" / "markets.json.gz", "rt")):
        sub = m.get("yes_sub_title") or ""
        q = m["title"] if not sub or sub.lower() in m["title"].lower() else f"{m['title']} [{sub}]"
        rows.append({"exchange": "Kalshi", "contract_id": m["ticker"], "event_id": m.get("event_ticker"), "event_title": m["_series"],
                     "question": " ".join(q.split()), "opened": (m.get("open_time") or "")[:10], "deadline": (m.get("expected_expiration_time") or "")[:10],
                     "closed": (m.get("close_time") or "")[:10], "resolved_yes": {"yes": 1.0, "no": 0.0}.get(m.get("result"), np.nan),
                     "volume": float(m.get("volume_fp") or 0), "price_key": m["ticker"]})
    return rows


def main() -> None:
    PROC.mkdir(parents=True, exist_ok=True)
    ART.mkdir(exist_ok=True)
    d = pd.DataFrame(polymarket() + kalshi()).sort_values(["exchange", "contract_id"], kind="stable").reset_index(drop=True)
    d["kind"] = d["question"].map(kind_of)
    d["in_scope"] = ~d["kind"].isin(["other", "leader exit or coup"])
    d["traded"] = d["volume"] >= MIN_VOLUME
    d["usable"] = d["traded"] & d["resolved_yes"].notna()
    d.to_csv(PROC / "contracts.csv", index=False)

    t = d.groupby(["exchange", "kind"]).agg(contracts=("contract_id", "size"), traded=("traded", "sum"), usable=("usable", "sum"),
                                            events=("event_id", "nunique")).reset_index()
    u = d[d["usable"]].groupby(["exchange", "kind"]).agg(resolved_yes_share=("resolved_yes", "mean"), median_volume=("volume", "median"),
                                                         first_opened=("opened", "min"), last_closed=("closed", "max")).reset_index()
    t = t.merge(u, on=["exchange", "kind"], how="left")
    t.to_csv(ART / "contracts_by_kind.csv", index=False)
    rng = np.random.default_rng(2026)
    pool = d[d["traded"]]
    pick = pd.concat([pool[pool["in_scope"]].sample(60, random_state=rng), pool[pool["kind"] == "other"].sample(60, random_state=rng),
                      pool[pool["kind"] == "leader exit or coup"].sample(20, random_state=rng)])
    pick[["exchange", "contract_id", "kind", "in_scope", "question"]].to_csv(ART / "audit_sample.csv", index=False)

    print(f"{len(d)} yes/no contracts; {int(d['traded'].sum())} with volume of {MIN_VOLUME:,} or more; {int((d['usable'] & d['in_scope']).sum())} of those in scope and resolved")
    print(t.round(3).to_string(index=False))
    print("""
Caveats
- Coverage: Polymarket events under seventeen conflict-related tags and Kalshi series with a
  conflict word in the title, as listed on the download date; contracts filed under other
  tags or titles are missed. Nearly all are from 2025 and 2026.
- Coding: kinds come from wording rules and have not been fully checked by hand. Several
  contracts in one event (the same question with different deadlines) are not independent;
  tests must cluster on the event.
- Unobservable: who traded and what they knew; whether a thin market's price meant anything.""")


if __name__ == "__main__":
    main()
