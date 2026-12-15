"""Sabotage step 11: daily series of Chinese pressure on Taiwan and Japan.

Three open sources, joined into one table with a row per day:

- Japan Coast Guard: Chinese government vessels in the contiguous zone and territorial sea
  of the Senkaku Islands, every day since September 2012 (parsed from the monthly reports
  in data/raw/comparison/japan_senkaku_jcg/; the parsed table matches each report's total).
- Chen, "PLA sorties around Taiwan" (Harvard Dataverse doi:10.7910/DVN/3HNOBO, CC0):
  aircraft per day as reported by Taiwan's defence ministry, and ships from August 2022.
- Median Monitor's compilation of the same ministry bulletins (Taiwan Open Government Data
  Licence), 31 August 2024 on, which separates aircraft, median-line crossings, navy ships
  and official (coast guard and other government) ships and dates each to the activity day.

Two things about the Taiwan aircraft series decide how it may be used:
- Until 4 August 2022 the ministry reported only aircraft entering the air defence
  identification zone, and only on days when some did; a day without a bulletin is a zero.
  From 5 August 2022 it reports every aircraft detected around Taiwan, every day. The two
  eras (column `taiwan_era`) are different measures and are never pooled or compared.
- Chen's dates are sometimes the publication day, not the activity day. Median Monitor is
  used from the day it starts; the overlap is used to measure the disagreement.

Writes data/processed/china_daily.csv and artifacts/china_daily_summary.csv,
china_daily_overlap.csv.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "artifacts"
DAILY_ADIZ_START = pd.Timestamp("2020-09-17")     # the ministry's regular bulletins begin
ALL_AIRCRAFT_START = pd.Timestamp("2022-08-05")   # reporting widens to all detected aircraft, and ships


def main() -> None:
    sk = pd.read_csv(RAW / "comparison/japan_senkaku_jcg/derived/senkaku_daily_parsed.csv", parse_dates=["date"])
    sk = sk.rename(columns={"contiguous_zone_vessels": "senkaku_contiguous", "territorial_sea_vessels": "senkaku_territorial"}).set_index("date")
    sk = sk[["senkaku_contiguous", "senkaku_territorial"]]

    ch = pd.read_csv(RAW / "published_aggregates/taiwan_pla_sorties_dataverse_chen/JapanandBattleship.csv")
    ch["date"] = pd.to_datetime(ch["date"])
    n_dup = int(ch["date"].duplicated().sum())
    ch = ch.groupby("date")[["pla_aircraft_sorties", "plan_vessel_sorties"]].max()       # a doubled date keeps its larger count

    mm = pd.DataFrame(json.loads((RAW / "comparison/taiwan_mnd_medianmonitor/days.json").read_text())["days"])
    mm["date"] = pd.to_datetime(mm["date"])
    mm = mm.set_index("date")

    days = pd.date_range(sk.index.min(), max(sk.index.max(), mm.index.max()), freq="D")
    d = pd.DataFrame(index=days).join(sk)
    d.index.name = "date"

    air = ch["pla_aircraft_sorties"].reindex(days)
    era1 = (days >= DAILY_ADIZ_START) & (days < ALL_AIRCRAFT_START)
    air[era1] = air[era1].fillna(0)                                  # no bulletin = no entry, in the first era only
    air[days < DAILY_ADIZ_START] = np.nan
    ships = ch["plan_vessel_sorties"].reindex(days)
    ships[days < ALL_AIRCRAFT_START] = np.nan
    use_mm = days >= mm.index.min()
    air[use_mm] = mm["aircraft_sorties"].reindex(days)[use_mm]
    ships[use_mm] = mm["plan_vessels"].reindex(days)[use_mm]
    d["taiwan_aircraft"] = air
    d["taiwan_navy_ships"] = ships
    d["taiwan_median_line"] = mm["median_line_crossings"].reindex(days)
    d["taiwan_official_ships"] = mm["official_ships"].reindex(days)
    d["taiwan_era"] = np.select([era1, (days >= ALL_AIRCRAFT_START)], ["zone entries only", "all aircraft detected"], default="")
    d["taiwan_source"] = np.where(use_mm, "Median Monitor", np.where(days >= DAILY_ADIZ_START, "Chen", ""))
    d.to_csv(PROC / "china_daily.csv")

    rows = []
    for col in ("senkaku_contiguous", "senkaku_territorial", "taiwan_aircraft", "taiwan_navy_ships", "taiwan_median_line", "taiwan_official_ships"):
        for era, m in (("zone entries only", d["taiwan_era"] == "zone entries only"), ("all aircraft detected", d["taiwan_era"] == "all aircraft detected")) if col == "taiwan_aircraft" else (("", d[col].notna()),):
            s = d.loc[m, col].dropna()
            if len(s):
                rows.append({"series": col, "era": era, "first_day": s.index.min().date(), "last_day": s.index.max().date(), "days": len(s),
                             "missing_days_inside": int((s.index.max() - s.index.min()).days + 1 - len(s)), "mean": s.mean(), "median": s.median(),
                             "share_of_days_zero": (s == 0).mean(), "max": s.max()})
    t = pd.DataFrame(rows)
    t.to_csv(ART / "china_daily_summary.csv", index=False)
    print(t.round(2).to_string(index=False))

    both = ch.join(mm[["aircraft_sorties", "plan_vessels"]], how="inner").dropna(subset=["pla_aircraft_sorties", "aircraft_sorties"])
    shifted = ch["pla_aircraft_sorties"].shift(-1, freq="D").reindex(both.index)      # Chen's value for the next day
    o = pd.DataFrame([{"days_in_both": len(both), "same_aircraft_count": float((both["pla_aircraft_sorties"] == both["aircraft_sorties"]).mean()),
                       "same_count_one_day_later_in_chen": float((shifted == both["aircraft_sorties"]).mean()),
                       "correlation_same_day": both["pla_aircraft_sorties"].corr(both["aircraft_sorties"]),
                       "same_ship_count": float((both["plan_vessel_sorties"] == both["plan_vessels"]).mean()), "duplicated_dates_in_chen": n_dup}])
    o.to_csv(ART / "china_daily_overlap.csv", index=False)
    print("\noverlap of the two Taiwan sources:\n" + o.round(3).to_string(index=False))
    print("""
Caveats
- Coverage: Taiwan before 17 September 2020 is not usable (occasional reports only); ships
  around Taiwan are reported from 5 August 2022; coast guard ships near Taiwan only from
  31 August 2024. Balloons are not in any open daily series.
- Coding: the Taiwan counts are what the ministry chose to publish, and its reporting rule
  changed in August 2022; the two eras are kept apart. Before September 2024 the date may
  be the publication day (see the overlap table), so day-level tests on the Taiwan series
  need a one-day tolerance. A missing bulletin in the first era is read as zero.
- Unobservable: activity the ministry or the coast guard did not detect or did not report.""")


if __name__ == "__main__":
    main()
