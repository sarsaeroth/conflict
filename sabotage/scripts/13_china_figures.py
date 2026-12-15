"""Sabotage step 13: figures for the China comparison (one plot per file, absolute scales).

Reads artifacts/china_trigger_tests.csv and china_trigger_curves.csv (step 12).
Writes artifacts/fig_china_triggers.png, fig_china_transit_curve.png, fig_china_arms_curve.png.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ART = Path(__file__).resolve().parents[1] / "artifacts"


def curve(c: pd.DataFrame, trigger: str, title: str, name: str) -> None:
    s = c[(c["trigger"] == trigger) & (c["series"] == "taiwan_aircraft") & (c["era"] == "all aircraft detected")]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(s["day"], s["mean_count"], color=["0.6" if k < 0 else "C3" if k > 0 else "0.85" for k in s["day"]])
    ax.axvline(0, color="k", lw=0.8)
    ax.set(ylim=(0, 40), xlabel="days from the event", ylabel="aircraft detected around Taiwan (mean per day)",
           title=f"{title} ({int(s['events'].iloc[0])} events, Aug 2022 on)")
    fig.savefig(ART / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t = pd.read_csv(ART / "china_trigger_tests.csv")
    h = t[((t["series"] == "taiwan_aircraft") & (t["era"] == "all aircraft detected")) | (t["series"] == "senkaku_contiguous")].iloc[::-1]
    labels = [f"{'Taiwan' if r.target == 'taiwan' else 'Senkakus'}: {r.trigger} (n={r.events})" for r in h.itertuples()]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(labels, h["change_as_share_of_mean"], color=["C3" if p < 0.05 else "0.6" for p in h["p_rise"]])
    ax.axvline(0, color="k", lw=0.8)
    ax.set(xlim=(-0.6, 0.6), xlabel="change in the week after, as a share of the series' average day",
           title="Chinese activity in the week after an event (red: rise with p<0.05, uncorrected)")
    ax.tick_params(axis="y", labelsize=8)
    fig.savefig(ART / "fig_china_triggers.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    c = pd.read_csv(ART / "china_trigger_curves.csv")
    curve(c, "Taiwan's president or vice-president transits the US", "After a presidential transit of the US", "fig_china_transit_curve.png")
    curve(c, "US arms sale notified to Congress", "After a US arms sale is notified", "fig_china_arms_curve.png")


if __name__ == "__main__":
    main()
