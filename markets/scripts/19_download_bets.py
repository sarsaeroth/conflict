"""Markets step 19: download who bet what on Manifold's conflict questions.

A download, like step 09, which kept only prices. This keeps one row per bet, to compare traders (step 20).

The bets are public, but they are individual people's activity. So user ids are replaced by running
numbers before anything is written to data/, no names are kept, and the only fact kept about
an account is the day it was opened. The files are git-ignored (Manifold's terms do not allow republishing
either) and only totals over many traders are published.

Takes about an hour and a half. A broken run resumes from .work/markets19/, which is deleted at the end
because it holds the original user ids.

Writes data/raw/manifold/bets.csv.gz, traders.csv.gz and bets_snapshot.txt.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data" / "raw" / "manifold", ROOT / "data" / "processed"
WORK = ROOT.parent / ".work" / "markets19"
API = "https://api.manifold.markets/v0"
KEEP = ["contractId", "userId", "createdTime", "outcome", "amount", "shares", "probBefore", "probAfter", "limitProb", "isApi", "isRedemption", "isCancelled", "isAnte"]
PAGE, PAUSE, THREADS = 1000, 0.15, 3  # about 400 requests a minute; the published limit is 500


def get(url: str):
    for attempt in range(7):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=90) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (401, 403) or attempt == 6:
                raise
        except Exception:  # noqa: BLE001 - retry any network failure, then give up loudly
            if attempt == 6:
                raise
        time.sleep(4 * (attempt + 1))


def bets(contract: str) -> list[dict]:
    cache = WORK / f"bets_{contract}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    out, before = [], None
    while True:
        page = get(f"{API}/bets?contractId={contract}&limit={PAGE}" + (f"&before={before}" if before else ""))
        out += [{k: b.get(k) for k in KEEP} for b in page]
        time.sleep(PAUSE)
        if len(page) < PAGE:
            break
        before = page[-1]["id"]
    cache.write_text(json.dumps(out))
    return out


def account_opened(user: str) -> int | None:
    page = get(f"{API}/user/by-id/{user}")
    time.sleep(PAUSE)
    return page.get("createdTime") if page else None


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(PROC / "contracts_manifold.csv", dtype={"contract_id": str})
    want = c[c["usable"] & c["in_scope"]]["contract_id"].tolist()
    rows = []
    for i, cid in enumerate(want):
        rows += bets(cid)
        if i % 100 == 99:
            print(f"questions: {i + 1} of {len(want)}", flush=True)
    d = pd.DataFrame(rows[::-1], columns=KEEP)  # the interface lists newest first; some bets share a millisecond

    opened_file = WORK / "opened.json"
    opened = json.loads(opened_file.read_text()) if opened_file.exists() else {}
    ids = sorted(d["userId"].unique())
    todo = [u for u in ids if u not in opened]
    with ThreadPoolExecutor(THREADS) as pool:
        for start in range(0, len(todo), 300):
            part = todo[start:start + 300]
            opened.update(zip(part, pool.map(account_opened, part)))
            opened_file.write_text(json.dumps(opened))
            print(f"accounts: {len(opened)} of {len(ids)}", flush=True)

    number = {u: i + 1 for i, u in enumerate(ids)}
    d["trader"] = d.pop("userId").map(number)
    d = d.rename(columns={"contractId": "contract_id", "createdTime": "time_ms"}).sort_values(["contract_id", "time_ms"], kind="stable")
    d.to_csv(RAW / "bets.csv.gz", index=False)
    day = [dt.datetime.fromtimestamp(opened[u] / 1000, dt.timezone.utc).date().isoformat() if opened[u] else "" for u in ids]
    pd.DataFrame({"trader": range(1, len(ids) + 1), "account_opened": day}).to_csv(RAW / "traders.csv.gz", index=False)
    note = (f"downloaded {dt.date.today().isoformat()} from {API}: {len(want)} questions, {len(d)} bets, {len(ids)} traders "
            f"({sum(x == '' for x in day)} without an opening date)\n")
    (RAW / "bets_snapshot.txt").write_text(note)
    shutil.rmtree(WORK)
    print(note)


if __name__ == "__main__":
    main()
