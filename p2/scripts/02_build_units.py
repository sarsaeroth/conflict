"""P2 step 2: build the two analysis units.

1. war_sides.csv -- one row per decided war: each side's summed capabilities in
   the year before the war began, and which side won.
2. war_panel.csv -- one row per (war participant, year relative to war start),
   years -5..+10, with each indicator indexed to its pre-war (t-1) value.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
INDICATORS = ["cinc", "milex", "milper", "irst", "pec", "tpop", "gdp"]
WINDOW = range(-5, 11)


def baseline(sy: pd.DataFrame, ccode: int, start: int) -> pd.Series:
    """Capabilities at t-1; fall back to t when the state was not yet in the system."""
    for y in (start - 1, start):
        if (ccode, y) in sy.index:
            return sy.loc[(ccode, y)]
    return pd.Series(np.nan, index=INDICATORS)


def main() -> None:
    nmc = pd.read_csv(PROC / "nmc.csv")
    gdp = pd.read_csv(PROC / "gdp.csv")
    wars = pd.read_csv(PROC / "wars.csv")
    sy = nmc.merge(gdp[["ccode", "year", "gdp", "gdppc"]], on=["ccode", "year"], how="left")
    sy = sy.set_index(["ccode", "year"]).sort_index()

    war_start = wars.groupby("war_num")["start_year"].min().rename("war_start")
    wars = wars.join(war_start, on="war_num")

    # --- war-side table -------------------------------------------------
    rows = []
    for war_num, g in wars.groupby("war_num"):
        start = int(g["war_start"].iloc[0])
        # A state listed on both sides (it switched) is assigned to neither.
        switchers = g.groupby("ccode")["side"].nunique()
        g = g[~g["ccode"].isin(switchers[switchers > 1].index)]
        caps = {}
        for side in (1, 2):
            members = g.loc[g["side"] == side, "ccode"].unique()
            b = pd.DataFrame([baseline(sy[INDICATORS], c, start) for c in members])
            # A side's total is missing if any member is missing, so sums stay comparable.
            caps[side] = b.sum(skipna=False) if len(b) else pd.Series(np.nan, index=INDICATORS)
        won = {s: (g.loc[g["side"] == s, "outcome"] == "win").any() for s in (1, 2)}
        lost = {s: (g.loc[g["side"] == s, "outcome"] == "lose").any() for s in (1, 2)}
        if won[1] and lost[2] and not won[2]:
            winner = 1
        elif won[2] and lost[1] and not won[1]:
            winner = 2
        else:
            winner = 0  # tie, stalemate, transformed, ongoing
        row = {
            "war_num": war_num, "war_name": g["war_name"].iloc[0], "start_year": start,
            "end_year": int(g["end_year"].max()), "n_states": g["ccode"].nunique(),
            "initiator_side": int(g.loc[g["initiator"], "side"].mode().iloc[0]) if g["initiator"].any() else 0,
            "winner_side": winner, "bat_death": g["bat_death"].sum(min_count=1),
        }
        for ind in INDICATORS:
            a, b = caps[1][ind], caps[2][ind]
            ok = pd.notna(a) and pd.notna(b) and a > 0 and b > 0
            row[f"{ind}_side1"], row[f"{ind}_side2"] = a, b
            row[f"{ind}_logratio"] = np.log(a / b) if ok else np.nan  # side 1 over side 2
        rows.append(row)
    sides = pd.DataFrame(rows)
    sides.to_csv(PROC / "war_sides.csv", index=False)
    decided = sides[sides["winner_side"] > 0]
    print(f"wars: {len(sides)}; decided (one side won, the other lost): {len(decided)}")
    print("decided wars with both sides measured, per indicator:")
    print(decided[[f"{i}_logratio" for i in INDICATORS]].notna().sum().to_string())

    # --- participant event-time panel -----------------------------------
    recs = []
    for _, r in wars.iterrows():
        c, start = int(r["ccode"]), int(r["start_year"])
        if (c, start - 1) not in sy.index:
            continue
        base = sy.loc[(c, start - 1)]
        for k in WINDOW:
            if (c, start + k) not in sy.index:
                continue
            cur = sy.loc[(c, start + k)]
            rec = {"war_num": r["war_num"], "war_name": r["war_name"], "ccode": c, "state": r["state"],
                   "outcome": r["outcome"], "start_year": start, "end_year": int(r["end_year"]),
                   "rel_year": k, "at_war": start <= start + k <= int(r["end_year"])}
            for ind in ["milex", "milper", "irst", "pec", "gdp", "gdppc"]:
                b0 = base[ind]
                rec[f"{ind}_idx"] = cur[ind] / b0 if pd.notna(b0) and b0 > 0 else np.nan
            recs.append(rec)
    panel = pd.DataFrame(recs)
    panel.to_csv(PROC / "war_panel.csv", index=False)
    print(f"\nevent-time panel: {len(panel)} rows, "
          f"{panel.groupby(['war_num', 'ccode']).ngroups} war participations")


if __name__ == "__main__":
    main()
