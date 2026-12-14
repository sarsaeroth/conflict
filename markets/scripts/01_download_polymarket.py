"""Markets step 01: download closed Polymarket events under conflict-related tags.

This is a download, not an analysis: its output depends on the day it is run. The snapshot
it writes is the source file for later steps, which must not call the network. Re-running
replaces the snapshot and will change counts.

Polymarket's public 'gamma' interface lists events (a question or group of related
questions), each holding one or more markets (a single yes/no contract).

Writes data/raw/polymarket/events_closed.json.gz (every closed event carrying any of the
tags below, as returned) and snapshot.txt (date and counts).
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "polymarket"
API = "https://gamma-api.polymarket.com"
TAGS = ["geopolitics", "ukraine", "russia", "israel", "iran", "middle-east", "war", "military", "gaza", "china",
        "taiwan", "north-korea", "venezuela", "ceasefire", "syria", "india-pakistan", "world"]
PAGE = 100


def get(path: str, **params):
    url = f"{API}{path}?{urllib.parse.urlencode(params)}" if params else f"{API}{path}"
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-script", "Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read()   # large event pages are served compressed only
                return json.loads(gzip.decompress(body) if r.headers.get("Content-Encoding") == "gzip" else body)
        except Exception as e:  # noqa: BLE001 - retry any network failure, then give up loudly
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    events, by_tag = {}, {}
    for slug in TAGS:
        tag = get(f"/tags/slug/{slug}")
        cursor, by_tag[slug] = None, 0
        while True:   # paged by cursor: the offset form refuses large offsets
            reply = get("/events/keyset", tag_id=tag["id"], closed="true", limit=PAGE, **({"after_cursor": cursor} if cursor else {}))
            for e in reply["events"]:
                events.setdefault(e["id"], e).setdefault("_found_under", [])
                events[e["id"]]["_found_under"].append(slug)
            by_tag[slug] += len(reply["events"])
            cursor = reply.get("next_cursor")
            if not cursor or not reply["events"]:
                break
            time.sleep(0.2)
        print(f"{slug}: {by_tag[slug]} closed events", flush=True)
    ordered = [events[k] for k in sorted(events, key=int)]
    with gzip.open(OUT / "events_closed.json.gz", "wt", encoding="utf-8") as f:
        json.dump(ordered, f)
    n_markets = sum(len(e.get("markets", [])) for e in ordered)
    (OUT / "snapshot.txt").write_text(
        f"downloaded {dt.date.today().isoformat()} from {API}/events (closed=true)\n"
        f"tags: {', '.join(TAGS)}\n{len(ordered)} distinct events, {n_markets} markets\n"
        + "".join(f"  {k}: {v}\n" for k, v in by_tag.items()))
    print(f"{len(ordered)} distinct events, {n_markets} markets")


if __name__ == "__main__":
    main()
