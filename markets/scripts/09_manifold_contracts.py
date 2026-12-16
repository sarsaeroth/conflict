"""Markets step 09: code Manifold's questions and download their price paths.

Part coding, part download. Manifold questions are written by users, so the wording rules
of step 03 let in more that is not about fighting (a video game called Counter-Strike, a
candidate 'attacked' in a debate). Two extra conditions are applied here: the question must
name a state or armed group from a fixed list, and must not contain a short list of words
that mark other topics.

Kept: resolved yes or no, at least 20 distinct bettors (Manifold's stakes are play money, so
the number of people is the measure of attention, not volume).

For kept questions the bets are downloaded and reduced to the last probability in each
twelve-hour bucket, the same shape as the exchange price files.

Writes data/processed/contracts_manifold.csv, data/raw/manifold/prices.csv.gz,
artifacts/manifold_by_kind.csv, artifacts/audit_sample_manifold.csv.
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW, PROC, ART = ROOT / "data" / "raw" / "manifold", ROOT / "data" / "processed", ROOT / "artifacts"
spec = importlib.util.spec_from_file_location("code_contracts", HERE / "03_code_contracts.py")
rules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rules)
MIN_BETTORS, BUCKET, MAX_PAGES = 20, 43200, 30
ACTOR = re.compile(
    r"\b(russia\w*|ukrain\w*|putin|zelensk\w*|wagner|prigozhin|crimea\w*|israel\w*|idf|netanyahu|gaza\w*|hamas|hezbollah|iran\w*|"
    r"khamenei|houthi\w*|yemen\w*|leban\w*|syria\w*|assad|iraq\w*|china|chinese|taiwan\w*|north korea\w*|south korea\w*|kim jong|"
    r"venezuela\w*|maduro|guyana|pakistan\w*|india\w*|kashmir|armenia\w*|azerbaijan\w*|karabakh|nato|united states|u\.s\.|usa?|america\w*|"
    r"trump|biden|sudan\w*|ethiopia\w*|eritrea\w*|tigray|kosovo|serbia\w*|turkey|turkiye|saudi|niger|mali|myanmar|afghan\w*|taliban|"
    r"poland|baltic|estonia|moldova|transnistria|belarus\w*|greenland|panama|cuba|mexico|cartel\w*|strait|hormuz|red sea)\b", re.I)
OFF_TOPIC = re.compile(
    r"\b(counter-strike|steam|debate|game|movie|film|album|song|tweet\w*|manifold|mana|stock|shares|market cap|ai\b|gpt|openai|"
    r"schedule i|cannabis|covid|vaccine|supreme court|convicted|arrest\w*|shooting|shooter|terroris\w*|heart attack|panic attack|"
    r"shark|cyber\w*|hack\w*|ransomware|nfl|nba|ufc|chess|tennis|olympic\w*|world cup)\b", re.I)


def code() -> pd.DataFrame:
    rows = []
    for m in json.load(gzip.open(RAW / "questions.json.gz", "rt")):
        if m.get("resolution") not in ("YES", "NO"):
            continue
        q = " ".join(m["question"].split())
        kind = rules.kind_of(q)
        if kind != "other" and (not ACTOR.search(q) or OFF_TOPIC.search(q)):
            kind = "other"
        rows.append({"exchange": "Manifold", "contract_id": m["id"], "event_id": m["id"], "question": q,
                     "opened": pd.Timestamp(m["createdTime"], unit="ms").date().isoformat(),
                     "closed": pd.Timestamp(m.get("resolutionTime") or m.get("closeTime"), unit="ms").date().isoformat(),
                     "resolved_yes": float(m["resolution"] == "YES"), "bettors": int(m.get("uniqueBettorCount") or 0),
                     "volume": float(m.get("volume") or 0), "kind": kind})
    d = pd.DataFrame(rows).sort_values("contract_id", kind="stable").reset_index(drop=True)
    d["in_scope"] = ~d["kind"].isin(["other", "leader exit or coup"])
    d["usable"] = d["bettors"] >= MIN_BETTORS
    return d


def bets(contract: str) -> list[tuple[int, float]]:
    out, before = [], None
    for _ in range(MAX_PAGES):
        url = f"https://api.manifold.markets/v0/bets?contractId={contract}&limit=1000" + (f"&before={before}" if before else "")
        page = None
        for attempt in range(6):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=90) as r:
                    page = json.load(r)
                break
            except Exception:  # noqa: BLE001 - retry any network failure, then give up loudly
                if attempt == 5:
                    raise
                time.sleep(3 * (attempt + 1))
        out += [(b["createdTime"], b["probAfter"]) for b in page if b.get("probAfter") is not None and not b.get("isCancelled")]
        if len(page) < 1000:
            break
        before = page[-1]["id"]
    return out[::-1]  # the interface lists newest first; several bets can share a second, so order matters


def main() -> None:
    d = code()
    d.to_csv(PROC / "contracts_manifold.csv", index=False)
    t = d[d["usable"]].groupby("kind").agg(questions=("contract_id", "size"), resolved_yes_share=("resolved_yes", "mean"),
                                           median_bettors=("bettors", "median"), first_opened=("opened", "min"), last_closed=("closed", "max")).reset_index()
    t.to_csv(ART / "manifold_by_kind.csv", index=False)
    rng = np.random.default_rng(2026)
    pool = d[d["usable"]]
    pd.concat([pool[pool["in_scope"]].sample(60, random_state=rng), pool[pool["kind"] == "other"].sample(60, random_state=rng)])[
        ["contract_id", "kind", "question"]].to_csv(ART / "audit_sample_manifold.csv", index=False)
    print(t.round(3).to_string(index=False))

    want = d[d["usable"] & (d["kind"] != "other")]
    rows, truncated = [], 0
    for i, cid in enumerate(want["contract_id"]):
        pts = bets(cid)
        truncated += len(pts) >= MAX_PAGES * 1000
        if pts:
            s = pd.DataFrame(pts, columns=["t", "p"]).sort_values("t", kind="stable")
            s["b"] = s["t"] // 1000 // BUCKET * BUCKET + BUCKET
            last = s.groupby("b")["p"].last()
            rows += [(cid, int(b), float(p)) for b, p in last.items()]
        time.sleep(0.1)
        if i % 200 == 199:
            print(f"{i + 1} of {len(want)}", flush=True)
    out = pd.DataFrame(rows, columns=["contract_id", "timestamp", "price_yes"]).sort_values(["contract_id", "timestamp"], kind="stable")
    out.to_csv(RAW / "prices.csv.gz", index=False)
    (RAW / "prices_snapshot.txt").write_text(f"downloaded {pd.Timestamp.now().date()}: {len(want)} questions, {out['contract_id'].nunique()} with bets, "
                                             f"{len(out)} twelve-hour points; {truncated} questions cut off at {MAX_PAGES * 1000} bets (earliest bets missing)\n")
    print((RAW / "prices_snapshot.txt").read_text())


if __name__ == "__main__":
    main()
