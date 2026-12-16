"""Markets step 28: the bond results war by war, in a table that can be published.

Steps 25 and 27 take wars, dates and winners from Correlates of War, which forbids passing its files on. Blinding such a table would not help:
the wars are famous and the bond prices public, so each row could be recognised. Here the same wars are listed again from open pages, one source
per row (data/raw/handcoded_wars/), and the bond changes are computed afresh from those dates. No strength figures are included.

It doubles as a check, because the open pages do not always agree: three wars have no clear winner and China, not Japan, wins the war of 1937.
The rule for the winner was written after steps 25 and 27 had been seen, so this is a check on them and not a new test.

Reads data/raw/handcoded_wars/, bonds/ and bonds_more/. Writes artifacts/bond_wars_open.csv, bond_wars_open_tests.csv, fig_bonds_by_war.png.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"


def step(name: str):
    spec = importlib.util.spec_from_file_location(name[:2], Path(__file__).with_name(name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    rng = np.random.default_rng(2026)
    s25, s27 = step("25_bonds_and_winners.py"), step("27_more_bonds.py")
    b, _ = s25.load()
    more = s27.more_bonds(s27.yale())
    month = lambda d: int(d[:4]) * 12 + int(d[5:7])
    rows = []
    for r in pd.read_csv(ROOT / "data" / "raw" / "handcoded_wars" / "wars.csv").itertuples():
        t0, t1 = month(r.start), month(r.end)
        one, two = r.side_1.split("|"), r.side_2.split("|")
        priced = set(b.loc[b["t"].between(t0 - s25.BEFORE, t0 - 1), "country"])
        c = s25.changes(pd.concat([b, more[more["country"].isin(set(one + two) - priced)]]), t0, t1)
        has = [[m for m in side if m in c.index] for side in (one, two)]
        x, y = (c.loc[m].mean() for m in has)
        lead = (x - y).reindex(["outbreak", "last months of the war"])
        rows.append({"war": r.war, "start": r.start, "end": r.end, "side_1": ", ".join(has[0]), "side_2": ", ".join(has[1]), "winner": r.winner, "yield_1": round(x["yield before"], 2), "yield_2": round(y["yield before"], 2),
                     "lead_outbreak": round(lead.iloc[0], 3), "lead_last_months": round(lead.iloc[1], 3), "source": r.source})
    t = pd.DataFrame(rows)
    t.to_csv(ART / "bond_wars_open.csv", index=False)

    won = t[t["winner"] == "side 1"]
    sound = won[~won["war"].isin({"Sino-Soviet conflict", "Soviet suppression of Hungary"})]
    out = []
    for note, x in (("", won), (", without repudiated Soviet debt", sound)):
        out += [s25.share(f"lower yield before the war wins{note}", x["yield_2"] - x["yield_1"]), s25.share(f"better bonds at the outbreak wins{note}", x["lead_outbreak"]),
                s25.share(f"better bonds wins, last months of the war{note}", x["lead_last_months"]), s25.mean(f"winner's average lead, last months of the war{note}", x["lead_last_months"], rng),
                s25.mean(f"growth of the winner's lead{note}", x["lead_last_months"] - x["lead_outbreak"], rng)]

    # which change matters: the same wars with one list's dates and the other's winners (both lists are in the same order, checked by start year)
    listed, _ = s25.build(b, s25.load()[1], more)
    listed = listed.sort_values(["start", "war_num"]).reset_index(drop=True)
    mine = t.assign(order=t["start"].str[:4].astype(int) - t["war"].eq("Hungarian-Romanian War") * -1).reset_index(drop=True)
    if not (listed["start"].to_numpy() == mine["order"].to_numpy()).all():
        raise SystemExit("the two lists of wars do not line up")
    flip = np.where(mine["war"].eq("Second Sino-Japanese War"), -1, 1)
    clear = mine["winner"].eq("side 1")
    for p, col in (("at the outbreak", "lead_outbreak"), ("in the last months of the war", "lead_last_months")):
        theirs = listed["outbreak" if col == "lead_outbreak" else "last months of the war"]
        both = theirs.notna() & mine[col].notna()
        for label, lead, use in (("Correlates of War dates and winners", theirs, both), ("Correlates of War dates, open winners", theirs * flip, both & clear), ("open dates, Correlates of War winners", mine[col] * flip, both), ("open dates and winners", mine[col], both & clear)):
            out.append(s25.share(f"better bonds wins {p}, wars priced under both lists: {label}", lead[use]))
    out = pd.DataFrame(out)
    out.to_csv(ART / "bond_wars_open_tests.csv", index=False)

    v = t.dropna(subset=["lead_outbreak", "lead_last_months"], how="all").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.8, 6.8))
    ax.axvline(0, color="#9a9a9a", lw=1)
    ax.hlines(v.index, v["lead_outbreak"], v["lead_last_months"], color="#cccccc", lw=1.5, zorder=1)
    ax.scatter(v["lead_outbreak"], v.index, s=48, facecolors="none", edgecolors="#d1801f", linewidths=1.6, label="1 to 3 months in", zorder=3)
    ax.scatter(v["lead_last_months"], v.index, s=22, color="#2a6f97", label="last months of the war", zorder=2)
    ax.set_yticks(v.index, [f"{x.war} ({x.start[:4]}){'' if x.winner == 'side 1' else ' *'}" for x in v.itertuples()], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(-1, 1)
    ax.set_xlabel("winner's bonds minus loser's bonds, log change since before the war\n(right of zero: prices favoured the eventual winner)\n* no clear winner: first side in the table minus second", fontsize=8)
    ax.set_title("Bond prices and the side that went on to win", fontsize=10)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    fig.savefig(ART / "fig_bonds_by_war.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60)
    print(t.drop(columns="source").to_string(index=False), "\n")
    print(out.round(4).to_string(index=False))
    print("""
Caveats
- Coverage: the wars are those of step 27. 'lead' is side 1's bonds minus side 2's, log change since before the war; blank where a side had no price.
- Coding: one page per war, read by one coder; a different page could date or judge a war differently.
- Unobservable: a bond prices the chance of being paid, not of winning.""")


if __name__ == "__main__":
    main()
