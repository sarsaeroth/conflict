"""Markets step 08: prices from markets that never close.

A download, like steps 01, 02, 04 and 06. Two sources:

- Hyperliquid, an exchange run on its own blockchain, lists perpetual futures on oil, gold
  and other conventional assets that trade through weekends. Its public interface keeps
  about 5,000 candles per series, so four-hour candles reach back furthest (the contracts
  on conventional assets start in late 2025 or early 2026) and one-hour candles about seven
  months.
- Binance's public market-data mirror, for hourly bitcoin (from 2017) and tokenised gold
  (PAXG, from 2020): round-the-clock prices for events before Hyperliquid's contracts existed.

Writes data/raw/crypto/hyperliquid_<interval>.csv.gz, binance_1h.csv.gz and snapshot.txt
(series, start of candle in UTC seconds, open, high, low, close, volume).
"""
from __future__ import annotations

import datetime as dt
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "crypto"
HL = "https://api.hyperliquid.xyz/info"
BINANCE = "https://data-api.binance.vision/api/v3/klines"
HL_COINS = ["xyz:CL", "xyz:BRENTOIL", "xyz:NATGAS", "xyz:GOLD", "xyz:SILVER", "xyz:WHEAT", "xyz:VIX", "xyz:DXY", "xyz:XYZ100", "PAXG", "BTC"]
BINANCE_SYMBOLS = ["BTCUSDT", "PAXGUSDT"]


def fetch(url: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": "research-script", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.load(r)
        except Exception:  # noqa: BLE001 - retry any network failure, then give up loudly
            if attempt == 5:
                raise
            time.sleep(3 * (attempt + 1))


def hyperliquid(interval: str) -> pd.DataFrame:
    now = int(time.time() * 1000)
    rows = []
    for coin in HL_COINS:
        got = fetch(HL, {"type": "candleSnapshot", "req": {"coin": coin, "interval": interval, "startTime": 1500000000000, "endTime": now}})
        rows += [(coin, c["t"] // 1000, float(c["o"]), float(c["h"]), float(c["l"]), float(c["c"]), float(c["v"])) for c in got]
        time.sleep(0.3)
    return pd.DataFrame(rows, columns=["series", "start", "open", "high", "low", "close", "volume"])


def binance() -> pd.DataFrame:
    rows = []
    for sym in BINANCE_SYMBOLS:
        start = 1500000000000
        while True:
            got = fetch(f"{BINANCE}?symbol={sym}&interval=1h&limit=1000&startTime={start}")
            if not got:
                break
            rows += [(sym, k[0] // 1000, float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])) for k in got]
            if len(got) < 1000:
                break
            start = got[-1][0] + 1
            time.sleep(0.1)
    return pd.DataFrame(rows, columns=["series", "start", "open", "high", "low", "close", "volume"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    notes = [f"downloaded {dt.date.today().isoformat()}"]
    frames = {"hyperliquid_4h": hyperliquid("4h"), "hyperliquid_1h": hyperliquid("1h"), "binance_1h": binance()}
    for name, f in frames.items():
        f = f.drop_duplicates(["series", "start"]).sort_values(["series", "start"], kind="stable")
        f.to_csv(OUT / f"{name}.csv.gz", index=False)
        span = f.groupby("series")["start"].agg(["min", "max", "size"])
        for s, r in span.iterrows():
            notes.append(f"{name} {s}: {r['size']} candles, {dt.datetime.fromtimestamp(r['min'], dt.timezone.utc):%Y-%m-%d} to {dt.datetime.fromtimestamp(r['max'], dt.timezone.utc):%Y-%m-%d}")
    (OUT / "snapshot.txt").write_text("\n".join(notes) + "\n")
    print("\n".join(notes))


if __name__ == "__main__":
    main()
