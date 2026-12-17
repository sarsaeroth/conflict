"""Drafting step 09: Russian war deaths by region. Documented deaths, regional characteristics, and official mortality.

Two of the sources carry rows about single people (officers by name; links to death notices). Those are read in memory,
only counts are written, and the checksum is taken of the counts. Run with --record to list new files.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SUMS = RAW / "checksums.csv"
MAP = "https://s3.zona.media/infographics/bodycount/main.538209c3e673f799c377.js.br"  # version of 7 December 2026
BESS = "https://raw.githubusercontent.com/abessudnov/ruCasualtiesPublic/29aa86c8d838b0825684bfd26fe1e34246f67d1c/"
KOBAK = "https://raw.githubusercontent.com/dkobak/excess-mortality-war/d03ed7406a1cfd76f3b77810f176e612597fc106/deaths-by-age-gender-region-year/"
KINDS = ["national guard", "motor rifle", "airborne", "pilots", "sailors", "marines", "tank", "artillery", "engineers", "other", "no data", "special forces",
         "volunteers", "mobilised", "signals", "air defence", "chemical defence", "private company", "security service", "air ground crew", "prisoners", "conscripts"]


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=300) as r:
        data = r.read()
    if data[:2] == b"\x1f\x8b" and not url.endswith(".gz"):
        raise SystemExit(f"{url} came back compressed")
    return data


def counts() -> bytes:
    """Deaths by region, kind of soldier and day of death, out of the published map."""
    text = get(MAP).decode("utf-8")
    blocks = []
    for m in re.finditer(r"JSON\.parse\('(.*?)'\)", text, flags=re.S):
        s = m.group(1).replace("\\'", "'").replace("\\\\", "\\")
        if s.startswith(('[{"name":"###"', '{"X":', '[{"k":')):
            blocks.append(json.loads(s))
    regions, deaths, totals = blocks
    size = Counter()
    for y in deaths["Y"]:
        size[y["t"]] += sum(n for _, n in y["d"])
    # The map numbers the kinds without naming them; six are fixed by their published totals, which are all different
    named = {t["k"]: t["v"] for t in totals}
    for kind, russian in {"volunteers": "добровольцы", "mobilised": "мобилизованные", "prisoners": "заключенные", "motor rifle": "мотострелковые войска",
                          "private company": "ЧВК", "no data": "нет данных"}.items():
        if size[KINDS.index(kind)] != named[russian]:
            raise SystemExit(f"{kind}: the map's numbering has changed")
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["mediazona_name", "kind", "day", "deaths"])  # day 0 is 24 February 2022
    w.writerows(sorted((regions[y["r"]]["name"], KINDS[y["t"]], d, n) for y in deaths["Y"] for d, n in y["d"]))
    return out.getvalue().encode()


def bessudnov() -> bytes:
    """Deaths by region to 12 April 2023, as Bessudnov (2023) had them."""
    rows = csv.DictReader(io.StringIO(get(BESS + "dfFatalitiesAnonymised.csv").decode("utf-8-sig")))
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["region", "deaths"])
    w.writerows(sorted(Counter(r["region"] for r in rows).items()))
    return out.getvalue().encode()


def main() -> None:
    known = {r["file"]: r["sha256"] for r in csv.DictReader(SUMS.open())}
    jobs = {"russia_losses/region_kind_day.csv": counts, "russia_regions/deaths_to_april_2023.csv": bessudnov}
    for f in ("regionCharacteristics.csv", "census2021_nMen16-615.csv", "census_2010_ethn.csv"):
        jobs[f"russia_regions/{f}"] = lambda f=f: get(BESS + f)
    f = "deaths-by-age-gender-region-year-1990-2023.csv.gz"
    jobs[f"russia_mortality/{f}"] = lambda: get(KOBAK + f)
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
