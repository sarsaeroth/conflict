"""Drafting step 11: payments Russian regions offer for signing a military contract, from three public sources.

GOGOV      a consumer site's running table of all regions, read from the Internet Archive's copies (April 2024 to November 2026)
NGE        Novaya Gazeta Europe's month-by-month table of the 51 regions that raised their payment at least once, February 2022 to June 2024
CIT        addresses of the Conflict Intelligence Team's briefs, the source for data/raw/handcoded_bonuses/changes.csv (not fetched here)

Neither table states a licence, so both stay out of git. Run with --record to list new files.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import html
import io
import re
import sys
import time
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SUMS = RAW / "checksums.csv"
COPIES = """20240426012207 20240907134106 20240924181952 20241001031319 20241007212309 20241122220557 20250108203928 20250121045803 20250204200605
20250207000720 20250207192226 20250405140353 20250424133329 20250501034459 20250604072608 20250609171928 20250702150742 20250707224135
20250731070211 20250831062752 20251021162154 20251208113603 20251215140002 20260113141014 20260119102229 20260127153546 20260202105357
20260220033659 20260305145802 20260418073737 20260423135214 20261019185632 20261106022705""".split()  # the first archived copy of each distinct version of the table


def get(url: str) -> bytes:
    for wait in (0, 20, 60):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=180) as r:
                b = r.read()
            return gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b
        except OSError as e:
            print(f"{url}: {e}")
    raise SystemExit(f"{url} could not be fetched")


def plain(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def gogov() -> bytes:
    """One row per region and version: the two sums, the note on other payments, and the source the site linked."""
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["copied", "updated", "slug", "region", "first_sum", "regional", "other", "source"])
    for c in COPIES:
        t = get(f"http://web.archive.org/web/{c}id_/https://gogov.ru/articles/contract-payroll").decode("utf-8", "replace")
        day = re.search(r"Обновлено:?\s*(?:<[^>]+>\s*)*(\d\d)\.(\d\d)\.(\d{4})", t)
        table, = [x for x in re.findall(r"<table.*?</table>", t, flags=re.S) if "contract-payroll/" in x]
        for tr in re.findall(r"<tr.*?</tr>", table, flags=re.S):
            td = re.findall(r"<td.*?</td>", tr, flags=re.S)
            if td:
                slug = re.search(r'contract-payroll/([^"#/]+)', td[0]).group(1)
                w.writerow([c, f"{day[3]}-{day[2]}-{day[1]}", slug, plain(td[0]), *[re.sub(r"\D", "", plain(x)) for x in td[1:3]], plain(td[3]),
                            " ".join(re.findall(r'<a[^>]*href="(http[^"]+)"', tr))])
        time.sleep(5)
    return out.getvalue().encode()


def main() -> None:
    known = {r["file"]: r["sha256"] for r in csv.DictReader(SUMS.open())}
    jobs = {"russia_bonuses/gogov.csv": gogov, "russia_bonuses/novaya_gazeta_europe.tsv": lambda: get("https://datawrapper.dwcdn.net/6tz90/1/dataset.csv")}
    bad = []
    for name, job in jobs.items():
        path = RAW / name
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            path.write_bytes(job())
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if name not in known and "--record" in sys.argv:
            known[name] = got
        if known.get(name) != got:
            bad.append(name)
        print(f"{name}: {path.stat().st_size:,} bytes, {'checksum matches' if known.get(name) == got else 'CHECKSUM DIFFERS OR IS NOT RECORDED'}")
    if "--record" in sys.argv:
        with SUMS.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["file", "sha256"])
            w.writerows(sorted(known.items()))
    if bad:
        raise SystemExit(f"{len(bad)} file(s) differ from the copies this analysis used: {', '.join(bad)}")


if __name__ == "__main__":
    main()
