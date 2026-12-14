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
INDICATORS = ["cinc", "milex", "milex5", "milex_ppp25", "milex_ppp100", "milper", "irst", "pec", "tpop", "gdp"]
RAW = PROC.parent / "raw"
SWITCH = 1914  # NMC reports military spending in pounds before this year and dollars from it
WINDOW = range(-5, 11)
COVERAGE = 0.9
LAST_DATA_YEAR = 2022


def baseline(sy: pd.DataFrame, ccode: int, start: int) -> pd.Series:
    """Capabilities at t-1; fall back to t when the state was not yet in the system."""
    for y in (start - 1, start):
        if (ccode, y) in sy.index:
            return sy.loc[(ccode, y)]
    # Capability data end in 2022. For a war that starts later, use the latest year there is.
    if start - 1 > LAST_DATA_YEAR and (ccode, LAST_DATA_YEAR) in sy.index:
        return sy.loc[(ccode, LAST_DATA_YEAR)]
    return pd.Series(np.nan, index=INDICATORS)


def main() -> None:
    nmc = pd.read_csv(PROC / "nmc.csv")
    gdp = pd.read_csv(PROC / "gdp.csv")
    wars = pd.read_csv(PROC / "wars.csv", parse_dates=["start_date", "end_date"])
    sy = nmc.merge(gdp[["ccode", "year", "gdp", "gdppc", "gdp_interpolated"]], on=["ccode", "year"], how="left")
    sy = sy.set_index(["ccode", "year"]).sort_index()
    # Military spending at something closer to purchasing power. There is no nominal GDP
    # for these years from which to compute price levels, so spending is divided by GDP
    # per capita to a power: 0.25 (roughly how price levels rise with income) and 1.0
    # (spending counted in units of the state's own average income, as if the whole
    # budget bought local labour). Only ratios between sides in one year are meaningful.
    sy["milex_ppp25"] = sy["milex"] / sy["gdppc"] ** 0.25
    sy["milex_ppp100"] = sy["milex"] / sy["gdppc"]
    # Constant prices: UK retail prices for the pound years, US consumer prices after.
    uk = pd.read_csv(RAW / "prices" / "uk_rpi_long_run.csv", comment="#").set_index("year")["index"]
    us = pd.read_csv(RAW / "prices" / "us_cpi_long_run.csv", comment="#").set_index("year")["index"]
    yr = sy.index.get_level_values("year")
    deflator = pd.Series(np.where(yr < SWITCH, yr.map(uk), yr.map(us)), index=sy.index)
    sy["milex_real"] = sy["milex"] / deflator
    # milex5: military spending averaged over the five years up to and including each year,
    # so that the pre-war value (taken at t-1) covers t-5..t-1 and is less affected by a
    # build-up for the war itself. Needs at least three of the five years. Nominal values are
    # averaged; within one side-to-side ratio the currency unit is the same.
    sy["milex5"] = (sy.groupby(level="ccode")["milex"].rolling(5, min_periods=3).mean().droplevel(0))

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
            # A side's total is the sum over members with data, and is kept only if those
            # members hold at least COVERAGE of the side's combined capability (CINC), so
            # a missing minor ally does not discard the war and a missing major one does.
            if len(b):
                weight = b["cinc"].fillna(0)
                share = pd.Series({i: weight[b[i].notna()].sum() / weight.sum() if weight.sum() > 0 else
                                   float(b[i].notna().all()) for i in INDICATORS})
                caps[side] = b.sum(min_count=1).where(share >= COVERAGE)
            else:
                caps[side] = pd.Series(np.nan, index=INDICATORS)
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
            "start_date": g["start_date"].min(), "end_date": g["end_date"].max(),
            "ongoing": bool(g["ongoing"].any()), "source": g["source"].iloc[0],
            "capability_year": min(start - 1, LAST_DATA_YEAR),
        }
        row["days"] = (row["end_date"] - row["start_date"]).days + 1
        for side in (1, 2):
            row[f"deaths_side{side}"] = g.loc[g["side"] == side, "bat_death"].sum(min_count=1)
        interp = sy.reindex([(c, y) for c in g["ccode"].unique() for y in (start - 1, start)])["gdp_interpolated"]
        row["gdp_interpolated"] = bool(interp.fillna(False).astype(bool).any())
        for ind in INDICATORS:
            a, b = caps[1][ind], caps[2][ind]
            ok = pd.notna(a) and pd.notna(b) and a > 0 and b > 0
            row[f"{ind}_side1"], row[f"{ind}_side2"] = a, b
            row[f"{ind}_logratio"] = np.log(a / b) if ok else np.nan  # side 1 over side 2
        rows.append(row)
    sides = pd.DataFrame(rows)
    # The same ratios with the initiator on top. COW's side label is not neutral (side 1 is
    # the winner in nearly every war), so every model is oriented by who started the war.
    sign = sides["initiator_side"].map({1: 1.0, 2: -1.0})
    for ind in INDICATORS:
        sides[f"{ind}_init_logratio"] = sides[f"{ind}_logratio"] * sign
    # spending per soldier: a rough measure of quality that is not just size
    sides["milex_per_soldier_init_logratio"] = sides["milex_init_logratio"] - sides["milper_init_logratio"]
    # burden: spending as a share of GDP. The units of the two series differ, but they
    # cancel when one side's share is divided by the other's.
    sides["milex_burden_init_logratio"] = sides["milex_init_logratio"] - sides["gdp_init_logratio"]
    for name, own in (("initiator", sides["initiator_side"]), ("target", 3 - sides["initiator_side"])):
        for col in ("deaths", "milper", "tpop", "gdp"):
            sides[f"{col}_{name}"] = np.where(own == 1, sides[f"{col}_side1"], sides[f"{col}_side2"])
    sides["result"] = np.select(
        [sides["ongoing"], sides["winner_side"] == 0, sides["winner_side"] == sides["initiator_side"]],
        ["ongoing", "no decision", "initiator wins"], default="target wins")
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
            for ind in ["milex", "milex_real", "milper", "irst", "pec", "gdp", "gdppc"]:
                b0 = base[ind]
                rec[f"{ind}_idx"] = cur[ind] / b0 if pd.notna(b0) and b0 > 0 else np.nan
                # spending before and after the currency switch cannot be compared
                if ind.startswith("milex") and (start - 1 < SWITCH) != (start + k < SWITCH):
                    rec[f"{ind}_idx"] = np.nan
            recs.append(rec)
    panel = pd.DataFrame(recs)
    panel.to_csv(PROC / "war_panel.csv", index=False)
    print(f"\nevent-time panel: {len(panel)} rows, "
          f"{panel.groupby(['war_num', 'ccode']).ngroups} war participations")


if __name__ == "__main__":
    main()
