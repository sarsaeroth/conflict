"""Drafting step 19: foreign recruits of the Russian army by country and month of contract, out of lists published by Ukraine's "I Want to Live" project.

The pages name every man. They are read in memory, only counts are written, and the checksum is taken of the counts.
The project's table of countries by size range is fetched too; its page reserves all rights, so that file is git-ignored. Run with --record to list a new file.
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
COUNTRIES = "https://stoprussianrecruiters.org/russia-foreign-recruitment-countries"
BANDS = {"1,000+": "1000+", "500–999": "500-999", "100–499": "100-499", "<100": "1-99"}
# The page's names and ISO codes, matched by hand; places without a code of their own stay blank ("Congo" may be either state)
ISO = dict(x.split("=") for x in (
    "Armenia=ARM|Azerbaijan=AZE|Kazakhstan=KAZ|Kyrgyzstan=KGZ|Tajikistan=TJK|Uzbekistan=UZB|Yemen=YEM|Belarus=BLR|Moldova=MDA|Cuba=CUB|Colombia=COL|Burundi=BDI|"
    "Cameroon=CMR|Egypt=EGY|Kenya=KEN|Zimbabwe=ZWE|China=CHN|Nepal=NPL|Sri Lanka=LKA|Turkmenistan=TKM|Peru=PER|Congo=|Ghana=GHA|Mali=MLI|Nigeria=NGA|Sierra Leone=SLE|"
    "Sudan=SDN|Uganda=UGA|Abkhazia=|Bangladesh=BGD|Georgia=GEO|India=IND|Indonesia=IDN|Iraq=IRQ|Philippines=PHL|Latvia=LVA|Serbia=SRB|Panama=PAN|Algeria=DZA|Angola=AGO|"
    "Benin=BEN|Botswana=BWA|Burkina Faso=BFA|CAR=CAF|Chad=TCD|Côte d'Ivoire=CIV|Ethiopia=ETH|Gabon=GAB|Gambia=GMB|Guinea=GIN|Guinea-Bissau=GNB|Liberia=LBR|Libya=LBY|"
    "Madagascar=MDG|Malawi=MWI|Mauritania=MRT|Mauritius=MUS|Morocco=MAR|Namibia=NAM|Niger=NER|Rwanda=RWA|Senegal=SEN|Somalia=SOM|South Africa=ZAF|South Sudan=SSD|"
    "Tanzania=TZA|Togo=TGO|Tunisia=TUN|Zambia=ZMB|Afghanistan=AFG|Bahrain=BHR|Cambodia=KHM|Iran=IRN|Israel=ISR|Japan=JPN|Jordan=JOR|Kuwait=KWT|Lebanon=LBN|Malaysia=MYS|"
    "Mongolia=MNG|Myanmar=MMR|Oman=OMN|Pakistan=PAK|Palestine=PSE|Qatar=QAT|Saudi Arabia=SAU|South Korea=KOR|South Ossetia=|Syria=SYR|Taiwan=TWN|Thailand=THA|Turkey=TUR|"
    "UAE=ARE|Vietnam=VNM|Albania=ALB|Andorra=AND|Austria=AUT|Belgium=BEL|Bosnia and Herzegovina=BIH|Bulgaria=BGR|Croatia=HRV|Czech Republic=CZE|Denmark=DNK|Estonia=EST|"
    "Finland=FIN|France=FRA|Germany=DEU|Greece=GRC|Hungary=HUN|Ireland=IRL|Italy=ITA|Lithuania=LTU|Malta=MLT|Montenegro=MNE|Netherlands=NLD|North Macedonia=MKD|Norway=NOR|"
    "Poland=POL|Portugal=PRT|Romania=ROU|Slovakia=SVK|Slovenia=SVN|Spain=ESP|Sweden=SWE|Switzerland=CHE|United Kingdom=GBR|Anguilla=AIA|Belize=BLZ|Canada=CAN|"
    "Costa Rica=CRI|Dominican Republic=DOM|El Salvador=SLV|Guatemala=GTM|Haiti=HTI|Honduras=HND|Mexico=MEX|USA=USA|Argentina=ARG|Bolivia=BOL|Brazil=BRA|Chile=CHL|"
    "Ecuador=ECU|Paraguay=PRY|Suriname=SUR|Uruguay=URY|Venezuela=VEN|American Samoa=ASM|Australia=AUS|Fiji=FJI|New Caledonia=NCL").split("|"))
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


def bands() -> bytes:
    """How many recruits per country, as a range. The page is "All rights reserved", so the table stays out of git."""
    with urllib.request.urlopen(urllib.request.Request(COUNTRIES, headers={"User-Agent": "research-script"}), timeout=120) as r:
        text = re.sub(r"<(script|style|svg).*?</\1>", " ", r.read().decode("utf-8"), flags=re.S)
    lines = [re.sub(r"\s+", " ", html.unescape(x)).strip() for x in re.split(r"<[^>]+>", text.replace("<!-- -->", ""))]
    lines = [x for x in lines if x]
    start = next(i for i, x in enumerate(lines) if x.startswith("Full breakdown by country"))
    out, band, continent = io.StringIO(), "", ""
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["country", "iso3", "continent", "recruits"])
    for x in lines[start + 1:]:
        if x.startswith("*North") or x.startswith("* North"):
            break
        if x.split()[0] in BANDS:
            band = BANDS[x.split()[0]]
        elif x in ("Africa", "Asia", "Europe", "North America", "South America", "Oceania"):
            continent = x
        elif x in ISO:
            w.writerow([x, ISO[x], continent, band])
    return out.getvalue().encode()


def fetch_bands() -> None:
    name = "handcoded_foreigners/country_bands.csv"
    known = {r["file"]: r["sha256"] for r in csv.DictReader(SUMS.open())}
    data = (RAW / name).read_bytes() if (RAW / name).exists() else bands()
    if known.get(name) != hashlib.sha256(data).hexdigest():
        raise SystemExit(f"{name}: differs from the table this analysis used (the page is kept up to date by its owners)")
    (RAW / name).write_bytes(data)
    print(f"{name}: matches the checksum")


def main() -> None:
    fetch_bands()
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
