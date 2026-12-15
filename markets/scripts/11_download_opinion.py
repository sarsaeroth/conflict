"""Markets step 11: download Opinion's politics markets and their daily prices (local only).

A download, like steps 01, 02, 04 and 06: its output depends on the day it is run, and
re-running replaces it. Opinion is a crypto prediction exchange on BNB Chain. Its public
market data needs no account or key, but its terms give no right to republish, so the
files are git-ignored: anyone can re-run this script, and only results derived from them
belong in the repository. See data/raw/opinion/SOURCE.txt.

A market is either binary (one yes/no contract) or categorical (several contracts under one
question, such as a list of dates); both kinds are taken, open and resolved.

Traps, checked on the first run:
- the price series does not stop when a contract resolves: it runs on, one value a day, for
  months. Cut it at `resolved` before any test.
- days without a trade appear to carry the last price forward, and the first price can come
  weeks after the contract was listed. Contracts that never traded have no series.
- the same market can be listed as open and as resolved, so the interface's totals add up to
  more than the number of distinct markets.

Writes data/raw/opinion/markets.json.gz (as returned), contracts.csv (one row per yes/no
contract), prices.csv.gz (contract_id, timestamp in seconds, price of yes from 0 to 1) and
snapshot.txt (date and counts).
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

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "opinion"
API = "https://openapi.opinion.trade/openapi"
POLITICS = 1      # label id, from /label
PAGE = 20         # the most the interface allows
PAUSE = 0.25      # seconds between requests; the documented limit is 15 a second


def get(path: str, **params):
    url = f"{API}{path}?{urllib.parse.urlencode(params)}"
    for attempt in range(5):
        try:
            time.sleep(PAUSE)
            req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
            with urllib.request.urlopen(req, timeout=60) as r:
                reply = json.loads(r.read())
            if reply.get("errno"):
                raise RuntimeError(f"{path}: {reply.get('errmsg')}")
            return reply["result"]
        except Exception:  # noqa: BLE001 - retry any failure, then give up loudly
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    markets, stated = {}, {}
    for status in ("activated", "resolved"):
        page = 1
        while True:
            r = get("/market", labelId=POLITICS, marketType=2, status=status, sortBy=1, limit=PAGE, page=page)
            found = r.get("list") or []
            stated[status] = r.get("total")
            for m in found:
                markets[m["marketId"]] = m
            if not found or page * PAGE >= r["total"]:
                break
            page += 1
    ordered = [markets[k] for k in sorted(markets)]
    with gzip.open(OUT / "markets.json.gz", "wt", encoding="utf-8") as f:
        json.dump(ordered, f)

    rows, prices = [], []
    for m in ordered:
        for c in (m.get("childMarkets") or [m]):
            rows.append({"contract_id": c["marketId"], "market_id": m["marketId"], "market": m["marketTitle"], "contract": c["marketTitle"],
                         "status": c.get("statusEnum"), "created": c.get("createdAt"), "cutoff": c.get("cutoffAt"), "resolved": c.get("resolvedAt"),
                         "volume": c.get("volume"), "yes_token": c.get("yesTokenId"), "no_token": c.get("noTokenId"), "result_token": c.get("resultTokenId")})
            if c.get("yesTokenId"):
                h = get("/token/price-history", token_id=c["yesTokenId"], interval="1d")
                prices += [(c["marketId"], int(p["t"]), float(p["p"])) for p in (h.get("history") or [])]
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "contracts.csv", index=False)
    p = pd.DataFrame(prices, columns=["contract_id", "timestamp", "price"]).sort_values(["contract_id", "timestamp"])
    p.to_csv(OUT / "prices.csv.gz", index=False)
    text = (f"downloaded {dt.date.today().isoformat()} from {API} (label 'Politics')\n"
            f"markets listed by the interface: {stated}; distinct markets saved: {len(ordered)}\n"
            f"yes/no contracts: {len(t)}; with a price history: {p['contract_id'].nunique()}; daily prices: {len(p)}\n")
    (OUT / "snapshot.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
