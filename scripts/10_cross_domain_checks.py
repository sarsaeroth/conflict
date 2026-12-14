"""Follow-ups to 08_cross_domain.py.

A. Split by kind of cyber operation. Covert signaling predicts that coercive
   operations cluster around military action and espionage does not; the
   intelligence-contest view predicts that neither does.
B. Crisis clustering.
   B1. Do cyber incidents fall inside active militarized disputes more often
       than their dates would by chance?
   B2. Does the cross-domain co-occurrence survive a null that only moves
       events within their calendar year? If it does, the link is faster than
       year-to-year swings in how hot a dyad is.

Nulls shift the follow-up (or cyber) dates by a random circular offset per dyad:
over the whole 2000-2014 window ("span"), or within each calendar year ("year").
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "artifacts"
N_PERM = 5_000
CAT = {1: "coercive", 4: "coercive", 2: "espionage", 3: "espionage"}

_spec = importlib.util.spec_from_file_location("xd", ROOT / "scripts" / "08_cross_domain.py")
xd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xd)
START, END, SPAN = xd.START, xd.END, xd.SPAN


def load_events(table: str = "dcid_v2_normalized.csv") -> pd.DataFrame:
    cyber = xd.load_cyber(table)
    pairs = {frozenset((r.actor, r.target)) for r in cyber.itertuples()}
    dyad_of = {frozenset((r.actor, r.target)): r.dyad for r in cyber.itertuples()}
    kin = xd.load_kinetic(pairs)
    kin["dyad"] = [dyad_of[frozenset((a, t))] for a, t in zip(kin["actor"], kin["target"])]
    kin["kind"] = "kinetic"
    ev = pd.concat([cyber, kin], ignore_index=True)
    ev = ev[(ev["date"] >= START) & (ev["date"] <= END)].dropna(subset=["date"]).copy()
    ev["t"] = (ev["date"] - START).dt.days
    return ev


def dispute_intervals(dyads: dict) -> dict:
    """Days on which each dyad had an active militarized dispute with the two states on opposite sides."""
    b = pd.read_csv(RAW / "mid" / "MIDB 5.0.csv")
    b = b[b["endyear"] >= 2000].copy()
    b.loc[b["stday"] < 1, "stday"] = 1
    b.loc[b["endday"] < 1, "endday"] = 28
    b["s"] = pd.to_datetime(dict(year=b["styear"], month=b["stmon"].clip(lower=1), day=b["stday"]), errors="coerce")
    b["e"] = pd.to_datetime(dict(year=b["endyear"], month=b["endmon"].clip(lower=1), day=b["endday"]), errors="coerce")
    active = {dy: np.zeros(SPAN, dtype=bool) for dy in dyads.values()}
    for _, g in b.groupby("dispnum"):
        for i, x in g.iterrows():
            for j, y in g.iterrows():
                if i < j and x["sidea"] != y["sidea"]:
                    dy = dyads.get(frozenset((x["ccode"], y["ccode"])))
                    if dy is None:
                        continue
                    s, e = max(x["s"], y["s"]), min(x["e"], y["e"])
                    lo, hi = max((s - START).days, 0), min((e - START).days, SPAN - 1)
                    if lo <= hi:
                        active[dy][lo:hi + 1] = True
    return active


def main() -> None:
    ev = load_events()
    rng = np.random.default_rng(2026)
    kin = ev[ev["domain"] == "kinetic"]
    cyb = ev[ev["domain"] == "cyber"]
    print(cyb["kind"].value_counts().to_string())

    # --- A. split by kind of cyber operation, and B2. within-year null -----
    rows = []
    for kind in ("all cyber", "coercive", "espionage"):
        c = cyb if kind == "all cyber" else cyb[cyb["kind"] == kind]
        for w in (30, 90):
            for who in ("target", "same side"):
                for how in ("span", "year"):
                    for label, trig, fol in (("military -> cyber", kin, c), ("cyber -> military", c, kin)):
                        r = xd.follow_rate(trig, fol, who, w, how, rng)
                        rows.append({"cyber_kind": kind, "sequence": label, "follow_up_by": who,
                                     "window_days": w, "null_shift": how, **r})
    out = pd.DataFrame(rows)
    out.to_csv(ART / "cross_domain_by_kind.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))

    # --- B1. are cyber incidents inside active disputes? --------------------
    dyads = {frozenset((r.actor, r.target)): r.dyad for r in ev.itertuples()}
    active = dispute_intervals(dyads)
    rows = []
    for kind in ("all cyber", "coercive", "espionage"):
        c = cyb if kind == "all cyber" else cyb[cyb["kind"] == kind]
        t, dy = c["t"].to_numpy(), c["dyad"].to_numpy()
        obs = np.mean([active[d][x] for d, x in zip(dy, t)])
        base = np.mean([active[d].mean() for d in dy])  # exact expectation under a uniform shift
        sims = np.empty(N_PERM)
        uniq = np.unique(dy)
        for i in range(N_PERM):
            off = dict(zip(uniq, rng.integers(1, SPAN, len(uniq))))
            sims[i] = np.mean([active[d][(x + off[d]) % SPAN] for d, x in zip(dy, t)])
        rows.append({"cyber_kind": kind, "n_incidents": len(c), "share_during_dispute": obs,
                     "expected_share": base, "p_one_sided": (np.sum(sims >= obs) + 1) / (N_PERM + 1)})
    b1 = pd.DataFrame(rows)
    b1.to_csv(ART / "cyber_during_disputes.csv", index=False)
    print("\ncyber incidents that start during an active militarized dispute in the same dyad:")
    print(b1.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
