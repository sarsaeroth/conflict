"""P2 step 10: the wars added after the end of the COW list (2003).

The COW Inter-State War list stops at the 2003 invasion of Iraq. Step 1 appends the wars
since then that meet COW's rule (1,000 battle deaths among combatants in twelve months),
hand-coded in data/raw/wars_extension_2004_2026.csv. One of them is over (Nagorno-Karabakh,
2020) and enters every test in steps 4-9. Two are still being fought and enter none of
them; this step only sets them beside the historical record.

1. The added wars: who started them, how long they have run, and the initiator's
   advantage on each measure. Capability data end in 2022, so the 2026 war uses 2022.
2. What the one finished war changes: the headline shares and odds ratios on the COW list
   alone and with the extension.
3. Where the two unfinished wars sit: among finished wars at least as long as each has
   already run, how often the initiator won and how often the stronger side won.

Reads data/processed/war_sides.csv, wars.csv, nmc.csv.
Writes artifacts/extension_wars.csv, extension_effect.csv, extension_expectation.csv,
fig_extension_duration.png.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
PROC, ART = HERE.parent / "data" / "processed", HERE.parent / "artifacts"
spec = importlib.util.spec_from_file_location("core", HERE / "04_core.py")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
BLUE, RED, GREY = "#2a6f97", "#bc4749", "#9a9a9a"
MEASURES = ["gdp", "milex", "milper", "cinc"]


def added_wars(s: pd.DataFrame) -> pd.DataFrame:
    """Ratios are initiator over target; a ratio of 2 means the initiator's side had twice as much."""
    wars, nmc = pd.read_csv(PROC / "wars.csv"), pd.read_csv(PROC / "nmc.csv")
    rows = []
    for r in s[s["source"] == "extension"].itertuples():
        g = wars[wars["war_num"] == r.war_num]
        row = {"war": r.war_name, "start": r.start_date.date(), "status": "ongoing" if r.ongoing else r.result,
               "days": r.days,
               "initiator_side": ", ".join(g[g["side"] == r.initiator_side]["state"]),
               "target_side": ", ".join(g[g["side"] != r.initiator_side]["state"]),
               "capability_year": r.capability_year}
        for m in MEASURES:
            row[f"{core.NAMES[m]} ratio"] = np.exp(getattr(r, f"{m}_init_logratio"))
        # A late joiner without data (North Korea's spending) blanks the side total, so also
        # give the ratio between the states that started the war.
        a = g[(g["side"] == r.initiator_side) & (g["start_year"] == r.start_year)]["ccode"]
        b = g[(g["side"] != r.initiator_side) & (g["start_year"] == r.start_year)]["ccode"]
        yr = nmc[nmc["year"] == r.capability_year].set_index("ccode")["milex"]
        row["military spending ratio, original belligerents"] = yr.reindex(a).sum(min_count=len(a)) / yr.reindex(b).sum(min_count=len(b))
        row["deaths_initiator_side"], row["deaths_target_side"] = r.deaths_initiator, r.deaths_target
        rows.append(row)
    return pd.DataFrame(rows)


def effect(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, d in (("COW list, 1823-2003", s[s["source"] != "extension"]), ("with wars since 2003", s)):
        d = d[d["decided"]]
        k = int(d["init_won"].sum())
        rows.append({"wars": label, "result": "initiator won", "n_wars": len(d), "estimate": k / len(d),
                     "p": stats.binomtest(k, len(d), 0.5).pvalue})
        for m in ("gdp", "milex"):
            st = core.stronger(d, m, label)
            rows.append({"wars": label, "result": f"side with more {core.NAMES[m]} won", "n_wars": st["n_wars"],
                         "estimate": st["share"], "p": st["p"]})
            lg = core.logit(d, [m], m, label)[1]
            rows.append({"wars": label, "result": f"{core.NAMES[m]}: odds ratio per doubling", "n_wars": lg["n_wars"],
                         "estimate": lg["estimate"], "p": lg["p"]})
    return pd.DataFrame(rows)


def expectation(s: pd.DataFrame, allw: pd.DataFrame) -> pd.DataFrame:
    """Finished wars that lasted at least as long as an unfinished one has so far."""
    rows = []
    for r in allw[allw["ongoing"]].itertuples():
        long = s[s["days"] >= r.days]
        dec = long[long["decided"]]
        row = {"war": r.war_name, "days_so_far": r.days, "finished_wars_at_least_as_long": len(long),
               "share_of_all_finished_wars": len(long) / len(s),
               "no_decision": int((~long["decided"]).sum()), "initiator_won": int(dec["init_won"].sum()),
               "target_won": int((dec["init_won"] == 0).sum())}
        for m in ("gdp", "milex"):
            st = core.stronger(dec, m, "")
            row[f"side with more {core.NAMES[m]} won"] = f"{st['stronger_side_won']} of {st['n_wars']}"
        rows.append(row)
    return pd.DataFrame(rows)


def figure(s: pd.DataFrame, allw: pd.DataFrame) -> None:
    d = np.sort(s["days"].dropna().to_numpy())
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.step(d, np.arange(1, len(d) + 1) / len(d), where="post", color=BLUE)
    for r in allw[allw["source"] == "extension"].itertuples():
        share = (d <= r.days).mean()
        ax.plot(r.days, share, "o", color=RED if r.ongoing else GREY, ms=7)
        ax.annotate(r.war_name + (" (so far)" if r.ongoing else ""), (r.days, share), textcoords="offset points",
                    xytext=(-6, 6), ha="right", fontsize=8)
    ax.set_xscale("log")
    ax.set_xticks([7, 30, 90, 365, 1095, 3650])
    ax.set_xticklabels(["1 week", "1 month", "3 months", "1 year", "3 years", "10 years"])
    ax.set_ylim(0, 1)
    ax.set_xlabel("length of war")
    ax.set_ylabel("share of finished wars no longer than this")
    ax.set_title(f"The wars since 2003 against the length of {len(d)} finished wars")
    fig.savefig(ART / "fig_extension_duration.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    allw = core.load(include_ongoing=True)
    s = core.load()
    for name, tab in (("extension_wars", added_wars(allw)), ("extension_effect", effect(s)),
                      ("extension_expectation", expectation(s, allw))):
        tab.to_csv(ART / f"{name}.csv", index=False)
        print(f"\n{name}\n", tab.round(3).T.to_string() if name != "extension_effect" else tab.round(3).to_string(index=False))
    figure(s, allw)
    print("""
Caveats
- Coverage: the added wars were chosen by hand from press and encyclopedia summaries on COW's
  1,000-battle-death rule; the cases left out, with reasons, are in wars_extension_not_included.csv.
  The Twelve-Day War of 2025 is the closest call.
- Coding: battle deaths for the unfinished wars are lower bounds or missing (no usable count
  of Ukrainian military deaths). End dates of unfinished wars are the cut-off, 13 December 2026.
- Capability data end in 2022: the 2026 war is measured four years early, and Iran's 2022
  military spending in dollars is depressed by the exchange rate used, which inflates that ratio.
- One finished war cannot move any result much; the two unfinished ones are in no test.""")


if __name__ == "__main__":
    main()
