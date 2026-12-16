"""Markets step 21: how much the news covered each conflict, and how many people looked it up, day by day.

- GDELT 1.0 daily event files (https://www.gdeltproject.org/): one row is something one actor did to another as reported, with
  its place and the address of the article it came from. Free for any use, including republishing, with citation. About 17 GB
  in all, so each file is read in memory, reduced to one line of counts and dropped.
- Wikimedia page views (CC0): daily views by people of a fixed list of English Wikipedia articles for each conflict. Every
  article existed before 2022, so the list does not depend on what happened later. An article that changed title is
  listed under both, since views are stored by the title asked for.

An article counts for a theatre if any event taken from it involves the theatre's state or group or happened there.
'force' articles report a show of force, assault, fighting or mass violence (CAMEO roots 15, 18, 19, 20). 'calm' articles
report talks, agreements or de-escalation (codes in CALM) or have ceasefire, truce or peace in their address. An article can be both.

A broken run resumes from .work/markets21/. Days GDELT does not have are left empty, never filled with zero.
Writes data/processed/coverage_theatre_days.csv and attention_theatre_days.csv (both tracked).
"""
from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
WORK = ROOT.parent / ".work" / "markets21"
FIRST, LAST = "2021-10-01", "2026-12-13"
PLACES = {"ukraine": ({"UKR"}, {"UP"}), "iran": ({"IRN"}, {"IR"}), "gaza": ({"PSE"}, {"GZ", "WE"}), "lebanon": ({"LBN"}, {"LE"}), "yemen": ({"YEM"}, {"YM"}),
          "syria": ({"SYR"}, {"SY"}), "venezuela": ({"VEN"}, {"VE"}), "taiwan": ({"TWN"}, {"TW"}), "korea": ({"PRK"}, {"KN"})}   # actor code, place code (FIPS)
CALM = ("026", "027", "028", "0256", "036", "037", "039", "0356", "045", "046", "057", "087", "1056")
FORCE = ("15", "18", "19", "20")
PAGES = {"ukraine": ["Ukraine", "Volodymyr_Zelenskyy", "Russo-Ukrainian_War", "Donbas"], "iran": ["Iran", "Ali_Khamenei", "Islamic_Revolutionary_Guard_Corps", "Strait_of_Hormuz"],
         "gaza": ["Gaza_Strip", "Hamas", "Israeli–Palestinian_conflict", "Palestinians"], "lebanon": ["Lebanon", "Hezbollah"], "yemen": ["Yemen", "Houthi_movement", "Houthis"],
         "syria": ["Syria", "Bashar_al-Assad"], "venezuela": ["Venezuela", "Nicolás_Maduro"], "taiwan": ["Taiwan", "Cross-Strait_relations"],
         "korea": ["North_Korea", "Kim_Jong-un", "Kim_Jong_Un"], "india_pakistan": ["Kashmir", "India–Pakistan_relations"]}


def get(url: str) -> bytes | None:
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=180) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (401, 403) or attempt == 5:
                raise
        except Exception:  # noqa: BLE001 - retry any network failure, then give up loudly
            if attempt == 5:
                raise
        time.sleep(5 * (attempt + 1))


def day_counts(day: str) -> None:
    cache = WORK / f"{day}.json"
    if cache.exists():
        return
    body = get(f"https://data.gdeltproject.org/events/{day.replace('-', '')}.export.CSV.zip")
    if body is None:
        cache.write_text("null")
        return
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        e = pd.read_csv(z.open(z.namelist()[0]), sep="\t", header=None, dtype=str, quoting=3, usecols=[7, 17, 26, 28, 51, 57], on_bad_lines="skip")
    e = e[e[57].notna()]
    words = e[57].str.contains(r"cease-?fire|truce|peace", case=False)
    calm = e[26].str.startswith(CALM, na=False) | words
    force = e[28].isin(FORCE)
    out = {"all": int(e[57].nunique())}
    masks = {k: e[7].isin(a) | e[17].isin(a) | e[51].isin(g) for k, (a, g) in PLACES.items()}
    pair = {"IND", "PAK"}
    masks["india_pakistan"] = e[7].isin(pair) & e[17].isin(pair) & (e[7] != e[17])
    for k, m in masks.items():
        out[k] = [int(e.loc[m, 57].nunique()), int(e.loc[m & force, 57].nunique()), int(e.loc[m & calm, 57].nunique())]
    cache.write_text(json.dumps(out))


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(FIRST, LAST).strftime("%Y-%m-%d").tolist()
    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(day_counts, days)):
            if i % 100 == 99:
                print(f"{i + 1} of {len(days)} days", flush=True)
    rows, missing = [], []
    for d in days:
        c = json.loads((WORK / f"{d}.json").read_text())
        if c is None:
            missing.append(d)
            continue
        rows += [(k, d, *v, c["all"]) for k, v in c.items() if k != "all"]
    out = pd.DataFrame(rows, columns=["theatre", "day", "articles", "force_articles", "calm_articles", "all_articles"]).sort_values(["theatre", "day"])
    out.to_csv(PROC / "coverage_theatre_days.csv", index=False)
    print(f"{len(days) - len(missing)} days with files; GDELT has none for {missing}")

    rows = []
    for k, pages in PAGES.items():
        for p in pages:
            url = f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/{urllib.parse.quote(p, safe='')}/daily/{FIRST.replace('-', '')}/{LAST.replace('-', '')}"
            body = get(url)
            got = json.loads(body)["items"] if body else []
            print(f"{k}: {p}: {len(got)} days, {sum(i['views'] for i in got):,} views")
            rows += [(k, p, f"{i['timestamp'][:4]}-{i['timestamp'][4:6]}-{i['timestamp'][6:8]}", i["views"]) for i in got]
            time.sleep(0.5)
    a = pd.DataFrame(rows, columns=["theatre", "page", "day", "views"])
    a.groupby(["theatre", "day"], as_index=False)["views"].sum().to_csv(PROC / "attention_theatre_days.csv", index=False)


if __name__ == "__main__":
    main()
