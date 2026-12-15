"""Markets step 04: download the price history of every contract to be tested.

A download, like step 01. For each contract in data/processed/contracts.csv that is
resolved, traded (volume of 10,000 or more) and either in scope or a leader-exit contract,
fetch the price of 'yes' over its life: twelve-hour buckets on Polymarket.

Writes data/raw/polymarket/prices.csv.gz
(contract_id, timestamp in seconds, price of yes from 0 to 1) and prices_snapshot.txt.
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
POLY = "https://data-api.polymarket.com/v2/prices-history"


def get(url: str, **params):
    full = f"{url}?{urllib.parse.urlencode(params)}"
    for attempt in range(6):
        try:
            req = urllib.request.Request(full, headers={"User-Agent": "research-script", "Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, timeout=90) as r:
                body = r.read()
                return json.loads(gzip.decompress(body) if r.headers.get("Content-Encoding") == "gzip" else body)
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return None
            if attempt == 5:
                raise
            time.sleep(3 * (attempt + 1))
        except Exception:  # noqa: BLE001 - retry any other network failure, then give up loudly
            if attempt == 5:
                raise
            time.sleep(3 * (attempt + 1))


def polymarket(token: str) -> list[tuple[int, float]]:
    out, cursor = [], None
    while True:
        reply = get(POLY, tokenId=token, interval="max", bucketSeconds=43200, **({"cursor": cursor} if cursor else {}))
        if not reply:
            return out
        out += [(p["timestamp"], p["price"]) for p in reply.get("data", [])]
        cursor = (reply.get("pagination") or {}).get("next_cursor")
        if not cursor:
            return out


def main() -> None:
    d = pd.read_csv(ROOT / "data" / "processed" / "contracts.csv", dtype={"contract_id": str, "price_key": str, "event_title": str})
    d = d[d["usable"] & (d["in_scope"] | (d["kind"] == "leader exit or coup"))]
    notes = [f"downloaded {dt.date.today().isoformat()}"]
    for exchange, folder in (("Polymarket", "polymarket"),):
        rows, empty = [], 0
        sub = d[d["exchange"] == exchange]
        for i, r in enumerate(sub.itertuples()):
            pts = polymarket(r.price_key)
            empty += not pts
            rows += [(r.contract_id, t, p) for t, p in pts]
            time.sleep(0.05)
            if i % 500 == 499:
                print(f"{exchange}: {i + 1} of {len(sub)}", flush=True)
        out = pd.DataFrame(rows, columns=["contract_id", "timestamp", "price_yes"]).sort_values(["contract_id", "timestamp"], kind="stable")
        out.to_csv(RAW / folder / "prices.csv.gz", index=False)
        notes.append(f"{exchange}: {len(sub)} contracts asked for, {empty} with no price history, {len(out)} price points")
        print(notes[-1], flush=True)
    (RAW / "prices_snapshot.txt").write_text("\n".join(notes) + "\n")


if __name__ == "__main__":
    main()
