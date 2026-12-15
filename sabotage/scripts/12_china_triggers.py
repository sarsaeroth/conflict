"""Sabotage step 12: does Chinese pressure rise after the events China objects to?

The signal reading (notebook section 3) says acts answer offences. For Russia it failed:
operations did not follow aid announcements (steps 04, 08). This is the same test on
China, with daily series (step 11) and lists of events enumerated by class without sight
of the activity data (data/raw/triggers/, a hand-compiled source file with a URL per row: arms sales, visits,
transits, scheduled political dates, warship passages; for Japan, shrine visits, alliance
statements and acts concerning the Senkakus).

For each series and each list: the mean count in the seven days after an event minus the
mean in the seven days before it, averaged over events. Day 0 is left out of both windows
because some Taiwan dates are the publication day (step 11). The null shifts every event
in the list by the same random number of days, wrapping round the series' period, which
keeps the spacing between events and the series' own swings (10,000 shifts, seed 2026).
The two reporting eras of the Taiwan aircraft series are tested separately.

Writes artifacts/china_trigger_tests.csv, china_trigger_curves.csv.
"""
from __future__ import annotations

from pathlib import Path

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="Mean of empty slice")   # windows that fall in a gap of the series
ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw" / "triggers", ROOT / "data" / "processed", ROOT / "artifacts"
N_PERM, W, SPAN = 10_000, 7, 14
# (file, label, event labels kept). Only sub-classes the compiler believes complete are tested as headline lists
# (data/raw/triggers/SOURCE.txt); rows marked REACTIVE (Japanese protests at Chinese acts) are always dropped.
LISTS = {"taiwan": [("t1_arms_sales", "US arms sale notified to Congress", ["fms_notification_36b1"]),
                    ("t2_visits", "US congressional delegation visits Taiwan", ["us_congress_visit"]),
                    ("t2_visits", "leader of a diplomatic ally visits Taiwan", ["ally_leader_visit"]),
                    ("t3_transits_us", "Taiwan's president or vice-president transits the US", None),
                    ("t4_scheduled", "election, inauguration or national address", None),
                    ("t5_strait_transits", "foreign warship passes through the strait", ["us_ship_transit", "allied_ship_transit", "us_allied_joint_transit"])],
         "japan": [("j1_yasukuni", "prime minister's Yasukuni offering or visit", ["pm_offering", "pm_visit"]),
                   ("j1_yasukuni", "minister visits Yasukuni", ["minister_visit"]),
                   ("j2_statements", "Japan-US statement naming the Senkakus or Taiwan", None),
                   ("j3_senkaku_acts", "national act on the Senkakus or south-western defences", ["deployment", "gov_act", "survey", "white_paper"]),
                   ("j3_senkaku_acts", "minister's statement that Taiwan concerns Japan (list incomplete)", ["taiwan_statement"])]}
SERIES = {"taiwan": [("taiwan_aircraft", "zone entries only"), ("taiwan_aircraft", "all aircraft detected"), ("taiwan_navy_ships", ""), ("taiwan_median_line", ""), ("taiwan_official_ships", "")],
          "japan": [("senkaku_contiguous", ""), ("senkaku_territorial", "")]}


def windows(y: np.ndarray, idx: np.ndarray) -> tuple[float, int, np.ndarray]:
    """Mean of after-minus-before over events at positions idx; events too near an edge or a gap are dropped."""
    n = len(y)
    idx = idx[(idx - SPAN >= 0) & (idx + SPAN < n)]
    if not len(idx):
        return np.nan, 0, np.full(2 * SPAN + 1, np.nan)
    seg = y[idx[:, None] + np.arange(-SPAN, SPAN + 1)[None, :]]
    after, before = np.nanmean(seg[:, SPAN + 1:SPAN + 1 + W], axis=1), np.nanmean(seg[:, SPAN - W:SPAN], axis=1)
    ok = ~np.isnan(after) & ~np.isnan(before)
    return float(np.mean(after[ok] - before[ok])) if ok.any() else np.nan, int(ok.sum()), np.nanmean(seg[ok], axis=0) if ok.any() else np.full(2 * SPAN + 1, np.nan)


def main() -> None:
    d = pd.read_csv(PROC / "china_daily.csv", parse_dates=["date"]).set_index("date")
    rng = np.random.default_rng(2026)
    rows, curves = [], []
    for side, lists in LISTS.items():
        for fname, label, keep in lists:
            ev = pd.read_csv(RAW / f"{fname}.csv")
            ev = ev[(ev["date_precision"] == "day") & ~ev["notes"].fillna("").str.startswith("REACTIVE")]
            if keep:
                ev = ev[ev["event"].isin(keep)]
            dates = pd.to_datetime(ev["date"]).drop_duplicates().sort_values()
            for col, era in SERIES[side]:
                s = d[col] if not era else d[col].where(d["taiwan_era"] == era)
                s = s.loc[s.first_valid_index():s.last_valid_index()]
                y, n = s.to_numpy(float), len(s)
                idx = np.array([(t - s.index[0]).days for t in dates if s.index[0] <= t <= s.index[-1]])
                obs, used, curve = windows(y, idx)
                if used < 5:
                    continue
                sims = np.empty(N_PERM)
                for b in range(N_PERM):
                    sims[b] = windows(y, np.sort((idx + rng.integers(1, n)) % n))[0]
                sims = sims[~np.isnan(sims)]
                base = np.nanmean(y)
                rows.append({"target": side, "trigger": label, "series": col, "era": era, "events": used, "mean_change_after": obs, "series_mean": base,
                             "change_as_share_of_mean": obs / base, "null_mean": sims.mean(), "p_rise": float((sims >= obs).mean()),
                             "p_two_sided": float((np.abs(sims - sims.mean()) >= abs(obs - sims.mean())).mean())})
                for k, v in zip(range(-SPAN, SPAN + 1), curve):
                    curves.append({"target": side, "trigger": label, "series": col, "era": era, "day": k, "mean_count": v, "events": used})
    t = pd.DataFrame(rows)
    t.to_csv(ART / "china_trigger_tests.csv", index=False)
    pd.DataFrame(curves).to_csv(ART / "china_trigger_curves.csv", index=False)
    print(t.round(3).to_string(index=False))
    print(f"\n{int((t['p_rise'] < 0.05).sum())} of {len(t)} series-and-trigger pairs show a rise with p<0.05 before any correction")
    print("""
Caveats
- Coverage: the trigger lists were compiled from open sources on one day; a class may be
  incomplete (see data/raw/triggers/SOURCE.txt), and events of different weight count the
  same. The Taiwan series are short for some lists (few events in a reporting era).
- Coding: the Taiwan aircraft measure changed in August 2022; coast guard ships near Taiwan
  are reported only from late 2024. Dates of Taiwan activity can be a day late.
- Design: many pairs are tested, so some small p-values are expected by chance; the pairs
  chosen as headline tests are corrected with the rest in step 10. Events cluster (a visit
  in the week of an arms sale), so lists are not independent. China may react before an
  event that is announced in advance, which this before-and-after comparison would miss
  or reverse.
- Unobservable: responses outside these series (trade measures, cyber activity, balloons,
  cable damage), and what China would have done that week anyway.""")


if __name__ == "__main__":
    main()
