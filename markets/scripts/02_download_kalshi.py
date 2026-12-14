"""Markets step 02: download finished Kalshi contracts whose series title mentions conflict.

A download, like step 01: output depends on the day it is run, and later steps read the
snapshot without calling the network.

Kalshi groups contracts into series. The whole series list is fetched, series in the
Politics, World and Elections categories whose title matches a broad list of conflict words
are kept (broad on purpose: step 03 decides what is in scope), and every finished contract in
them is fetched from two places: the historical archive (settled before the exchange's
cutoff date) and the live listing (settled since).

Writes data/raw/kalshi/series.json.gz, markets.json.gz and snapshot.txt.
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "kalshi"
API = "https://api.elections.kalshi.com/trade-api/v2"
CATEGORIES = {"Politics", "World", "Elections"}
WORDS = re.compile(
    r"\b(war|ceasefire|cease-fire|invad\w*|invasion|strikes?|airstrikes?|military|troops|nuclear|ukrain\w*|russia\w*|putin|"
    r"zelensk\w*|israel\w*|gaza|hamas|hezbollah|iran\w*|khamenei|taiwan\w*|north korea\w*|venezuela\w*|maduro|coup|nato|"
    r"missiles?|peace|armistice|truce|annex\w*|crimea|syria\w*|houthi\w*|yemen|pakistan\w*|kashmir|regime|sanctions?|"
    r"china|chinese|greenland|cuba|lebanon|blockade|hostages?|hormuz)\b", re.I)


def get(path: str, **params):
    url = f"{API}{path}?{urllib.parse.urlencode(params)}" if params else f"{API}{path}"
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except Exception:  # noqa: BLE001 - retry any network failure (including rate limits), then give up loudly
            if attempt == 5:
                raise
            time.sleep(3 * (attempt + 1))


def all_markets(path: str, **params) -> list[dict]:
    out, cursor = [], None
    while True:
        page = get(path, limit=1000, **params, **({"cursor": cursor} if cursor else {}))
        out += page.get("markets", [])
        cursor = page.get("cursor")
        if not cursor or not page.get("markets"):
            return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    series = get("/series")["series"]
    keep = sorted((s for s in series if s.get("category") in CATEGORIES and WORDS.search(s["title"])), key=lambda s: s["ticker"])
    cutoff = get("/historical/cutoff")
    markets = {}
    for i, s in enumerate(keep):
        for m in all_markets("/historical/markets", series_ticker=s["ticker"]):
            markets[m["ticker"]] = {**m, "_series": s["ticker"], "_from": "historical"}
        for m in all_markets("/markets", series_ticker=s["ticker"], status="settled"):
            markets.setdefault(m["ticker"], {**m, "_series": s["ticker"], "_from": "live"})
        time.sleep(0.15)
        if i % 50 == 49:
            print(f"{i + 1} of {len(keep)} series, {len(markets)} contracts", flush=True)
    ordered = [markets[k] for k in sorted(markets)]
    with gzip.open(OUT / "series.json.gz", "wt", encoding="utf-8") as f:
        json.dump(keep, f)
    with gzip.open(OUT / "markets.json.gz", "wt", encoding="utf-8") as f:
        json.dump(ordered, f)
    with_any = len({m["_series"] for m in ordered})
    (OUT / "snapshot.txt").write_text(
        f"downloaded {dt.date.today().isoformat()} from {API}\n"
        f"{len(series)} series on the exchange; {len(keep)} in {sorted(CATEGORIES)} with a conflict word in the title\n"
        f"{len(ordered)} finished contracts in {with_any} of those series\n"
        f"historical archive holds contracts settled before {cutoff.get('market_settled_ts')}\n")
    print(f"{len(keep)} series kept, {len(ordered)} finished contracts in {with_any} series")


if __name__ == "__main__":
    main()
