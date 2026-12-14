"""Markets step 07: does the street price of the Iranian rial move on war news?

A first look at a peer-to-peer currency market. The free-market rate for the dollar in
Tehran is set between private buyers and sellers; the official rate is not used here.

For each dated event, the change in the street price of a dollar is measured from the last
quote before the event to 1, 7 and 30 days after, and placed in the distribution of every
change over the same number of days since October 2012. The percentile says how unusual
the move was; a rise in the price of the dollar is the rial weakening.

Events are a short list fixed in advance, limited to days when fighting involving Iran began,
escalated or stopped, plus two earlier shocks for scale.

Reads data/raw/rial/gregorian_imp.min.json.
Writes data/processed/rial_daily.csv, artifacts/rial_events.csv, fig_rial.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw" / "rial" / "gregorian_imp.min.json", ROOT / "data" / "processed", ROOT / "artifacts"
EVENTS = [
    ("2018-05-08", "United States leaves the nuclear deal", "shock"),
    ("2020-01-03", "Soleimani killed by a US strike", "escalation"),
    ("2024-04-13", "Iran's first direct attack on Israel", "escalation"),
    ("2024-10-01", "Iran's second missile attack on Israel", "escalation"),
    ("2024-10-26", "Israeli strikes on Iran", "escalation"),
    ("2025-06-13", "Israel begins strikes on Iran (Twelve-Day War)", "war begins"),
    ("2025-06-22", "US strikes Iranian nuclear sites", "escalation"),
    ("2025-06-24", "Ceasefire", "fighting stops"),
    ("2026-02-28", "US and Israeli strikes begin the 2026 war", "war begins"),
]
HORIZONS = (1, 7, 30)


def main() -> None:
    raw = json.loads(RAW.read_text())
    s = pd.Series({pd.Timestamp(k.replace("/", "-")): v.get("usd", {}).get("sell") for k, v in raw.items()}, dtype=float).sort_index()
    s = s[s > 0]
    daily = s.resample("D").last().ffill(limit=5)        # quotes are missing on some days; carry at most five
    pd.DataFrame({"date": daily.index.date, "toman_per_usd": daily.to_numpy(), "quoted": daily.index.isin(s.index)}).to_csv(PROC / "rial_daily.csv", index=False)
    lp = np.log(daily)
    rows = []
    for date, label, kind in EVENTS:
        d = pd.Timestamp(date)
        before = d - pd.Timedelta(days=1)
        row = {"date": date, "event": label, "kind": kind, "toman_per_usd_before": daily.get(before)}
        for h in HORIZONS:
            allch = (lp.shift(-(h - 1)) - lp.shift(1)).dropna()     # same construction for every day in the record
            ch = allch.get(d, np.nan)
            row[f"change_{h}d_pct"] = 100 * (np.exp(ch) - 1) if pd.notna(ch) else np.nan
            row[f"percentile_{h}d"] = 100 * (allch < ch).mean() if pd.notna(ch) else np.nan
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(ART / "rial_events.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(daily.index, daily.to_numpy() / 1000, color="#2a6f97", lw=1)
    for date, label, kind in EVENTS:
        ax.axvline(pd.Timestamp(date), color="#bc4749" if kind != "fighting stops" else "#588157", lw=0.8, alpha=0.8)
    ax.set_yscale("log")
    ax.set_ylabel("street price of one US dollar, thousand toman (log scale)")
    ax.set_title("Tehran street rate for the dollar, 2012-2026\n(red: escalation or war begins; green: ceasefire)", fontsize=10)
    fig.savefig(ART / "fig_rial.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    esc = t[t["kind"].isin(["escalation", "war begins"])]
    print(f"{int(daily.notna().sum())} days, {daily.index.min().date()} to {daily.index.max().date()}")
    print(t.round(1).to_string(index=False))
    for h in HORIZONS:
        col = esc[f"percentile_{h}d"].dropna()
        print(f"escalations and war starts, {h}-day change: {int((col > 50).sum())} of {len(col)} above the median day; median percentile {col.median():.0f}")
    print("""
Caveats
- Coverage: one currency and nine events, chosen by hand; this is a description, not a test.
  The 2026 quotes come during a war and may reflect a market that barely functioned.
- Coding: rates are scraped from one website's dealers' quotes; the day's last quote is used and
  the hour of each event is ignored, so a one-day change can miss or straddle the news.
- Unobservable: how much was traded at the quoted price, and how much of any move is
  sanctions or inflation news arriving on the same days.""")


if __name__ == "__main__":
    main()
