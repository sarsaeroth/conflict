"""Drafting step 19: foreign recruits of the Russian army by country and month of contract, out of lists published by Ukraine's "I Want to Live" project.

The pages name every man. They are read in memory, only counts are written, and the checksum is taken of the counts. Run with --record to list a new file.
"""
from __future__ import annotations

import csv
import hashlib
import html
import io
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SUMS = RAW / "checksums.csv"
SITE = "https://stoprussianrecruiters.org/news/"
PAGES = {  # page: the country, or None where headings name it
    "480-southeast-asians-russian-army-list-lavrov-asean-manila": None,
    "burundi-president-seeks-economic-ties-russia-731-burundians-signed-contracts-russian-army": "Burundi",
    "i-want-to-live-list-1487-armenians-russian-army-contracts-pashinyan-moscow-visit": "Armenia",
    "i-want-to-live-list-64-mexicans-russian-army-contracts": "Mexico"}
DAY = re.compile(r"\b(\d{4})-(\d{2})-\d{2}\b")


def count(page: str, country: str | None) -> Counter:
    with urllib.request.urlopen(urllib.request.Request(SITE + page, headers={"User-Agent": "research-script"}), timeout=120) as r:
        text = r.read().decode("utf-8")
    text = re.sub(r"<(script|style|svg).*?</\1>", " ", text, flags=re.S)
    text = html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"</(p|li|h\d|tr|div)>", "\n", text)))
    found: Counter = Counter()
    for line in (re.sub(r"\s+", " ", x).strip() for x in text.split("\n")):
        head = re.match(r"Citizens of (?:the )?([A-Z][a-z]+) Who Signed", line)
        if head and not country:
            here = head.group(1)
        elif re.match(r"\d{1,4} \S", line) and re.search("[А-Яа-я]", line) and len(line) < 400 and (DAY.search(line) or re.search(r"-\d{5,6}", line)):
            # A row holds the date of birth, then the contract date; a few hold only one of them. A death date would come last and is not wanted
            signed = [f"{y}-{m}" for y, m in DAY.findall(line) if int(y) >= 2022]
            found[(country or here, signed[0] if signed else "no date")] += 1
    return found


def main() -> None:
    total: Counter = Counter()
    for page, country in PAGES.items():
        total += count(page, country)
        time.sleep(2)
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["country", "month", "contracts"])
    w.writerows((c, m, n) for (c, m), n in sorted(total.items()))
    name, data = "handcoded_foreigners/contracts_by_month.csv", out.getvalue().encode()
    got = hashlib.sha256(data).hexdigest()
    known = {r["file"]: r["sha256"] for r in csv.DictReader(SUMS.open())}
    if "--record" in sys.argv and name not in known:
        known[name] = got
        (RAW / name).parent.mkdir(exist_ok=True)
        (RAW / name).write_bytes(data)
        with SUMS.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["file", "sha256"])
            w.writerows(sorted(known.items()))
    for c in sorted({c for c, _ in total}):
        print(f"{c}: {sum(n for (x, _), n in total.items() if x == c)} men")
    if known.get(name) != got:
        raise SystemExit("the lists have changed since this analysis: the tracked counts stay as they were")
    print("counts match the checksum")


if __name__ == "__main__":
    main()
