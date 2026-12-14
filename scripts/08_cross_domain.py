"""Cross-domain pairs: do kinetic actions draw cyber replies, and vice versa?

Merges DCID v2.0 cyber incidents with COW Militarized Interstate Dispute
incident-level data (MIDIP 5.0) for the DCID dyads over the period both cover,
2000-09-01 to 2014-12-31. A "kinetic" event is any militarized action in MID:
a threat, display or use of force by one state against another.

Two questions:
  1. Adjacency -- in a dyad's merged timeline, how often is a cyber incident
     next to a kinetic one, against a null that shuffles the domain labels?
  2. Reply rates -- after a trigger in one domain, how often does an event in
     the other domain follow within W days, from the target (a reply) or from
     the same side (a combined campaign)? The null shifts the follow-up series
     by a random circular offset within each dyad, which keeps its volume and
     clustering but breaks its timing relative to the trigger. follow_rate() is
     shared with 10_cross_domain_checks.py and 15_robustness.py.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "artifacts"
START, END = pd.Timestamp("2000-09-01"), pd.Timestamp("2014-12-31")
SPAN = (END - START).days + 1
N_PERM = 5_000
WINDOWS = (30, 90, 365)
YEAR0 = np.array([(pd.Timestamp(f"{y}-01-01") - START).days for y in range(2000, 2016)])

_spec = importlib.util.spec_from_file_location("load", ROOT / "scripts" / "01_load_inspect.py")
_load = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_load)
NAME_TO_COW = {v: k for k, v in _load.COW_TO_NAME.items()}


def load_cyber(table: str = "dcid_v2_normalized.csv") -> pd.DataFrame:
    d = pd.read_csv(PROC / table, parse_dates=["start"])
    d = d[d["initiator_side"].isin(["A", "B"])].copy()
    a, b = d["state_a"].map(NAME_TO_COW), d["state_b"].map(NAME_TO_COW)
    d["actor"] = np.where(d["initiator_side"] == "A", a, b).astype(int)
    d["target"] = np.where(d["initiator_side"] == "A", b, a).astype(int)
    d["domain"] = "cyber"
    d = d.rename(columns={"start": "date", "name": "label"})
    d["level"] = d["severity"]
    d["kind"] = d["cyber_objective"].map({1: "coercive", 4: "coercive", 2: "espionage", 3: "espionage"})
    return d[["dyad", "date", "actor", "target", "domain", "level", "label", "kind"]]


def load_kinetic(pairs: set[frozenset]) -> pd.DataFrame:
    ip = pd.read_csv(RAW / "mid" / "MIDIP 5.0.csv")
    ip = ip[(ip["styear"] >= 2000) & (ip["stmon"] >= 1)].copy()
    ip["day_imputed"] = ip["stday"] < 1
    ip.loc[ip["day_imputed"], "stday"] = 15
    ip["date"] = pd.to_datetime(dict(year=ip["styear"], month=ip["stmon"], day=ip["stday"]), errors="coerce")
    rows = []
    for incid, g in ip.groupby("incidnum"):
        for _, actor in g[g["action"] > 0].iterrows():
            for _, other in g[g["insidea"] != actor["insidea"]].iterrows():
                if frozenset((actor["ccode"], other["ccode"])) in pairs:
                    rows.append({"date": actor["date"], "actor": int(actor["ccode"]), "target": int(other["ccode"]),
                                 "domain": "kinetic", "level": actor["hostlev"], "label": f"MID {incid} action {actor['action']}"})
    k = pd.DataFrame(rows).drop_duplicates(["date", "actor", "target"])
    return k


def adjacency(ev: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    def counts(dom: np.ndarray, dy: np.ndarray) -> dict[str, int]:
        same = dy[1:] == dy[:-1]
        a, b = dom[:-1][same], dom[1:][same]
        return {f"{x}->{y}": int(((a == x) & (b == y)).sum()) for x in ("cyber", "kinetic") for y in ("cyber", "kinetic")}
    dom, dy = ev["domain"].to_numpy(), ev["dyad"].to_numpy()
    obs = counts(dom, dy)
    groups = list(ev.groupby("dyad").indices.values())
    sims = {k: [] for k in obs}
    for _ in range(N_PERM):
        d = dom.copy()
        for idx in groups:
            d[idx] = rng.permutation(d[idx])
        c = counts(d, dy)
        for k in obs:
            sims[k].append(c[k])
    out = []
    for k in obs:
        v = np.asarray(sims[k])
        p = (np.sum(np.abs(v - v.mean()) >= abs(obs[k] - v.mean())) + 1) / (N_PERM + 1)
        out.append({"transition": k, "observed": obs[k], "null_mean": v.mean(), "p_two_sided": p})
    return pd.DataFrame(out)


def shift(t: np.ndarray, how: str, rng: np.random.Generator) -> np.ndarray:
    """Circularly shift day offsets, over the whole span or within each calendar year."""
    if how == "span":
        return (t + rng.integers(1, SPAN)) % SPAN
    yi = np.searchsorted(YEAR0, t, side="right") - 1
    start, length = YEAR0[yi], YEAR0[yi + 1] - YEAR0[yi]
    off = rng.integers(1, 365, size=len(YEAR0))[yi]  # one offset per year
    return start + (t - start + off) % length


def follow_rate(trig: pd.DataFrame, fol: pd.DataFrame, who: str, w: int, how: str, rng: np.random.Generator) -> dict:
    """Share of triggers followed within w days, against the shifted-follow-up null."""
    fol_by = {k: np.sort(g["t"].to_numpy()) for k, g in fol.groupby(["actor", "target"])}
    key = (lambda a, b: (b, a)) if who == "target" else (lambda a, b: (a, b))
    blocks = []  # (trigger times, follow-up times, dyad)
    for (a, b), g in trig.groupby(["actor", "target"]):
        f = fol_by.get(key(a, b))
        if f is not None:
            blocks.append((g["t"].to_numpy(), f, g["dyad"].iloc[0]))
    n = len(trig)

    def hits(shifted: dict | None) -> float:
        total = 0
        for t, f, dy in blocks:
            if shifted is not None:
                f = shifted[(dy, id(f))]
            total += int((np.searchsorted(f, t + w, "right") - np.searchsorted(f, t, "right") > 0).sum())
        return total / n

    obs = hits(None)
    sims = np.empty(N_PERM)
    dyads = sorted({b[2] for b in blocks})
    for i in range(N_PERM):
        # one offset draw per dyad, applied to every follow-up series in that dyad
        seed = dict(zip(dyads, rng.integers(0, 2**62, len(dyads))))
        shifted = {}
        for t, f, dy in blocks:
            shifted[(dy, id(f))] = np.sort(shift(f, how, np.random.default_rng(seed[dy])))
        sims[i] = hits(shifted)
    return {"n_triggers": n, "observed": obs, "null": sims.mean(), "p_one_sided": (np.sum(sims >= obs) + 1) / (N_PERM + 1)}


def reply_rates(ev: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    ev = ev.assign(t=(ev["date"] - START).dt.days)
    out = []
    for trig_dom, fol_dom in (("kinetic", "cyber"), ("cyber", "kinetic")):
        trig, fol = ev[ev["domain"] == trig_dom], ev[ev["domain"] == fol_dom]
        for who, label in (("target", "reply by target"), ("same side", "follow-up by same side")):
            for w in WINDOWS:
                r = follow_rate(trig, fol, who, w, "span", rng)
                out.append({"trigger": trig_dom, "followed_by": fol_dom, "who": label, "window_days": w,
                            "n_triggers": r["n_triggers"], "observed_rate": r["observed"], "null_rate": r["null"],
                            "p_one_sided": r["p_one_sided"]})
    return pd.DataFrame(out)


def main() -> None:
    cyber = load_cyber()
    pairs = {frozenset((r.actor, r.target)) for r in cyber.itertuples()}
    dyad_of = {frozenset((r.actor, r.target)): r.dyad for r in cyber.itertuples()}
    kin = load_kinetic(pairs)
    kin["dyad"] = [dyad_of[frozenset((a, t))] for a, t in zip(kin["actor"], kin["target"])]
    ev = pd.concat([cyber, kin], ignore_index=True)
    ev = ev[(ev["date"] >= START) & (ev["date"] <= END)].dropna(subset=["date"])
    ev = ev.sort_values(["dyad", "date", "domain"]).reset_index(drop=True)
    ev.to_csv(PROC / "cross_domain_events.csv", index=False)

    by = ev.pivot_table(index="dyad", columns="domain", values="date", aggfunc="count", fill_value=0)
    name = {v: k for k, v in NAME_TO_COW.items()}
    first = ev.groupby("dyad").first()
    by.insert(0, "states", [" - ".join(sorted(name.get(c, str(c)) for c in (first.loc[d, "actor"], first.loc[d, "target"]))) for d in by.index])
    by = by.sort_values("kinetic", ascending=False)
    by.to_csv(ART / "cross_domain_by_dyad.csv")
    print(f"window {START.date()} to {END.date()}: {int(by['cyber'].sum())} cyber incidents, "
          f"{int(by['kinetic'].sum())} kinetic actions, {len(by)} dyads, "
          f"{int(((by['cyber'] > 0) & (by['kinetic'] > 0)).sum())} with both")
    print(by.head(14).to_string())

    rng = np.random.default_rng(2026)
    adj = adjacency(ev, rng)
    adj.to_csv(ART / "cross_domain_adjacency.csv", index=False)
    print("\nconsecutive pairs in the merged dyad timelines:")
    print(adj.round(4).to_string(index=False))

    rr = reply_rates(ev, rng)
    rr.to_csv(ART / "cross_domain_reply_rates.csv", index=False)
    print("\nshare of triggers followed within the window:")
    print(rr.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
