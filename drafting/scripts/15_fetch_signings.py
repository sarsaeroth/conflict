"""Drafting step 15: how many men signed contracts, by region, recovered from published charts (the budget portal behind them cannot be reached).

istories.csv   contract soldiers and mobilised men by region, the data inside a map by iStories and the Conflict Intelligence Team (1 August 2024)
kluge.pdf      Russian Analytical Digest 329 (July 2025, CC BY-NC-ND): Figure 7 is drawn in vectors, 37 regions, recruits a day in the last quarter of 2024
kluge.jpeg     the same chart for March 2025 from Janis Kluge's blog, without Moscow Oblast
iStories and the blog state no licence, so all stay out of git. Run with --record to list new files.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SUMS = RAW / "checksums.csv"


def get(url: str) -> bytes:
    for wait in (0, 20, 60):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=180) as r:
                return r.read()
        except OSError as e:
            print(f"{url}: {e}")
    raise SystemExit(f"{url} could not be fetched")


def istories() -> bytes:
    t = get("https://static.istories.media/iframes/f5d70ecd443b4646acb273d7cf204ff5/index.html").decode()
    at = re.search(r"_Flourish_data\s*=\s*", t).end()
    rows = json.JSONDecoder().raw_decode(t[at:])[0]["choropleth"]
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["region", "share_of_men_18_50", "contract", "mobilised"])
    for r in rows:
        w.writerow([r["name"], *[v.replace(",", ".").replace(" ", "") for v in r["value"]]])
    return out.getvalue().encode()


def main() -> None:
    known = {r["file"]: r["sha256"] for r in csv.DictReader(SUMS.open())}
    blog = "https://substack-post-media.s3.amazonaws.com/public/images/7574534e-2360-43fb-9312-d4d8a4d87ac2_2055x1311.jpeg"
    jobs = {"russia_signings/istories.csv": istories, "russia_signings/kluge.pdf": lambda: get("https://d-nb.info/1377814971/34"), "russia_signings/kluge.jpeg": lambda: get(blog)}
    bad = []
    for name, job in jobs.items():
        path = RAW / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(job())
        s = hashlib.sha256(path.read_bytes()).hexdigest()
        if name not in known and "--record" in sys.argv:
            known[name] = s
        if known.get(name) != s:
            bad.append(name)
    if "--record" in sys.argv:
        with SUMS.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["file", "sha256"])
            w.writerows(sorted(known.items()))
    if bad:
        raise SystemExit(f"{len(bad)} file(s) differ from the copies this analysis used: {', '.join(bad)}")
    print("all files match")


if __name__ == "__main__":
    main()
