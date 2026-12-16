"""Markets step 17: counts of real conflict events from UCDP, by theatre and day.

Uppsala Conflict Data Program: Georeferenced Event Dataset 26.1 (final, to the end of 2025) and the provisional monthly
Candidate files for January to October 2026. CC BY 4.0. One row in UCDP is one event with at least one death, so strikes
that killed nobody, blockades and threats are not in it. Provisional files differ from final ones: events are
added and dropped when the year is closed.

Files already in place are left alone; each is checked against the checksum of the copy the analysis used.

Writes data/raw/ucdp/ (git-ignored for size) and data/processed/ucdp_theatre_days.csv (events and deaths a day).
"""
from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data" / "raw" / "ucdp", ROOT / "data" / "processed"
FILES = {
    "ged261-csv.zip": ("ged/ged261-csv.zip", "8c941d84954e555ee2e54f40fa04d9203bf1e2f962203d0a9930966c4947c667"),
    "GEDEvent_v26_01_26_09.csv": ("candidateged/GEDEvent_v26_01_26_09.csv", "134da9b3df08b65266802c4b662e572f396c70c92ab62297319be657540bcede"),
    "GEDEvent_v26_0_10.csv": ("candidateged/GEDEvent_v26_0_10.csv", "4f985429c1c16cc06e9246f61a3c3e2950b6a5549c59d93813cd6b8723fbc7e0"),
}
COLS = ["id", "country", "side_a", "side_b", "date_prec", "date_start", "best"]
FIRST, LAST = "2021-01-01", "2026-10-31"


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (path, digest) in FILES.items():
        if not (RAW / name).exists():
            req = urllib.request.Request("https://ucdp.uu.se/downloads/" + path, headers={"User-Agent": "research-script"})
            with urllib.request.urlopen(req, timeout=600) as r:
                (RAW / name).write_bytes(r.read())
        if hashlib.sha256((RAW / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{name}: differs from the copy this analysis used")


def theatre_masks(e: pd.DataFrame) -> dict[str, pd.Series]:
    """The events each group of questions is about. An event can count for two theatres (Israel striking Iran from Lebanon's war)."""
    both = e["side_a"] + " | " + e["side_b"]
    has = lambda x: both.str.contains(x, regex=False)
    israel, iran, us = has("Government of Israel"), has("Government of Iran"), has("Government of United States")
    return {
        "iran": iran & (israel | us),
        "lebanon": has("Hezbollah") & israel,
        "gaza": israel & (e["country"] == "Israel") & ~iran & ~has("Hezbollah"),
        "ukraine": has("Government of Russia") & has("Government of Ukraine"),
        "yemen": (e["country"] == "Yemen (North Yemen)") | has("Ansarallah"),
        "syria": e["country"] == "Syria",
        "venezuela": us & (has("Government of Venezuela") | has("Civilians")),
        "india_pakistan": has("Government of India") & has("Government of Pakistan"),
        "taiwan": has("Government of China") & has("Government of Taiwan"),
        "korea": has("Government of North Korea") & has("Government of South Korea"),
    }


def main() -> None:
    download()
    with zipfile.ZipFile(RAW / "ged261-csv.zip") as z:
        e = pd.read_csv(z.open("GEDEvent_v26_1.csv"), usecols=COLS, low_memory=False)
    e = pd.concat([e, *(pd.read_csv(RAW / n, usecols=COLS, low_memory=False) for n in list(FILES)[1:])]).drop_duplicates("id", keep="last")
    e["day"] = e["date_start"].str[:10]
    e = e[e["day"].between(FIRST, LAST) & (e["date_prec"] <= 3)].copy()          # drop events dated only to a month or year
    days = pd.date_range(FIRST, LAST).strftime("%Y-%m-%d")
    out = []
    for name, m in theatre_masks(e).items():
        g = e[m].groupby("day")["best"].agg(["size", "sum"]).reindex(days, fill_value=0)
        out.append(pd.DataFrame({"theatre": name, "day": days, "events": g["size"].to_numpy(), "deaths": g["sum"].to_numpy()}))
    d = pd.concat(out)
    d.to_csv(PROC / "ucdp_theatre_days.csv", index=False)
    print(d.assign(year=d["day"].str[:4]).pivot_table(index="theatre", columns="year", values="events", aggfunc="sum").to_string())
    print("""
Caveats
- Coverage: only events with a death; 2026 is provisional and stops at 31 October. Iran's 2026 war is recorded in few, large events.
- Coding: theatres are defined here by the two sides' names, not by UCDP.""")


if __name__ == "__main__":
    main()
