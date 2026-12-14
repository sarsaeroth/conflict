"""Markets step 06: list resolved yes/no questions about conflict on Manifold.

A download, like steps 01, 02 and 04. Manifold is a play-money venue: stakes are in its own
currency, anyone can open a question, and the opener usually resolves it. It is here because
it reaches back to 2022, before the real-money exchanges listed conflict contracts in number.

Its search is by words, so a fixed list of terms is searched and the results pooled.

Writes data/raw/manifold/questions.json.gz and snapshot.txt.
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "manifold"
API = "https://api.manifold.markets/v0/search-markets"
TERMS = ["ceasefire", "truce", "peace deal", "peace agreement", "war end", "invade", "invasion", "ground offensive", "troops",
         "strike", "airstrike", "attack", "bomb", "missile", "nuclear test", "nuclear weapon", "capture", "control of", "annex",
         "declare war", "at war", "military action", "coup", "regime", "blockade", "Strait of Hormuz", "Ukraine", "Russia",
         "Israel", "Gaza", "Hamas", "Hezbollah", "Iran", "Taiwan", "North Korea", "Venezuela", "Syria", "Yemen", "Houthi",
         "Lebanon", "Pakistan", "Armenia", "Azerbaijan", "Sudan", "Ethiopia", "Kosovo", "Crimea", "Kursk", "Bakhmut"]
PAGE = 1000


def get(**params) -> list[dict]:
    url = f"{API}?{urllib.parse.urlencode(params)}"
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=90) as r:
                return json.load(r)
        except Exception:  # noqa: BLE001 - retry any network failure, then give up loudly
            if attempt == 5:
                raise
            time.sleep(3 * (attempt + 1))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    found, per_term = {}, {}
    for term in TERMS:
        offset, n = 0, 0
        while True:
            page = get(term=term, filter="resolved", contractType="BINARY", sort="most-popular", limit=PAGE, offset=offset)
            for m in page:
                found.setdefault(m["id"], {k: v for k, v in m.items() if not k.startswith("creatorAvatar")}).setdefault("_terms", []).append(term)
            n += len(page)
            if len(page) < PAGE:
                break
            offset += PAGE
            time.sleep(0.3)
        per_term[term] = n
        time.sleep(0.3)
    ordered = [found[k] for k in sorted(found)]
    with gzip.open(OUT / "questions.json.gz", "wt", encoding="utf-8") as f:
        json.dump(ordered, f)
    busy = sum(1 for m in ordered if (m.get("uniqueBettorCount") or 0) >= 50)
    years = {}
    for m in ordered:
        y = dt.datetime.fromtimestamp(m["createdTime"] / 1000, dt.timezone.utc).year
        years[y] = years.get(y, 0) + 1
    (OUT / "snapshot.txt").write_text(
        f"downloaded {dt.date.today().isoformat()} from {API} (filter=resolved, contractType=BINARY)\n"
        f"{len(ordered)} distinct questions from {len(TERMS)} search terms; {busy} with 50 or more bettors\n"
        f"by year opened: {dict(sorted(years.items()))}\n" + "".join(f"  {k}: {v}\n" for k, v in per_term.items()))
    print(f"{len(ordered)} distinct questions; {busy} with 50 or more bettors; by year opened {dict(sorted(years.items()))}")


if __name__ == "__main__":
    main()
