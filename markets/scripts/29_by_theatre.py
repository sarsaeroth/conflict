"""Markets step 29: do the accuracy claims hold when whole wars are the unit?

Steps 05 and 15 resample events (one question with its ladder of deadlines). Questions about one war still rise and
fall together, and Page and Clemen (2013) resample whole competitions for that reason. Here four claims are repeated
with every question about one war (theatre) drawn or left out together. Design fixed in conflict-zdj.2.45 before running:

A. Polymarket: Brier gain of the price over a base rate (as step 05; and with the base rate taken from other theatres).
B. Polymarket: mean of outcome minus price, all prices.
C. Polymarket: the same for prices of 50% or more.
D. Manifold: mean of outcome minus price, all prices.

Theatres come from step 18's wording rules; a question that matches none is its own cluster by event. For each claim:
the estimate, a 95% interval and p from 10,000 resamples of whole clusters, and the estimate with each named theatre
left out in turn. A claim 'holds by theatre' if the interval excludes zero and no theatre's removal changes the sign.
With about ten large clusters a cluster bootstrap is too narrow (Cameron, Gelbach and Miller 2008): passing is necessary,
not sufficient. These are re-tests of claims already in step 99's table, not new rows for it.

Reads data/processed/ (forecasts, contracts, contracts_manifold) and data/raw/*/prices.csv.gz.
Writes artifacts/by_theatre_tests.csv and by_theatre_shares.csv (totals by theatre only).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC, ART = ROOT / "data" / "processed", ROOT / "artifacts"
N_PERM = 10_000


def step(name: str):
    spec = importlib.util.spec_from_file_location(name[3:], Path(__file__).with_name(name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def theatre(question: pd.Series, rules) -> np.ndarray:
    return np.select([question.str.contains(r, case=False) for _, r in rules], [n for n, _ in rules], "other")


def base_rate(d: pd.DataFrame, leave: str) -> np.ndarray:
    """Share that came true among contracts of the same kind outside this contract's `leave` group (NaN if none)."""
    tot = d.groupby("kind")["y"].agg(["sum", "count"])
    own = d.groupby(["kind", leave])["y"].agg(["sum", "count"])
    key = list(zip(d["kind"], d[leave]))
    s = tot.loc[d["kind"], "sum"].to_numpy() - own.loc[key, "sum"].to_numpy()
    n = tot.loc[d["kind"], "count"].to_numpy() - own.loc[key, "count"].to_numpy()
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def gain(d: pd.DataFrame, leave: str) -> float:
    b = base_rate(d, leave)
    ok = ~np.isnan(b)
    y, p = d["y"].to_numpy()[ok], d["p"].to_numpy()[ok]
    return float(((b[ok] - y) ** 2).mean() - ((p - y) ** 2).mean())


def gap(d: pd.DataFrame) -> float:
    return float((d["y"] - d["p"]).mean())


def test(label: str, d: pd.DataFrame, stat, rng: np.random.Generator) -> dict:
    d = d.reset_index(drop=True)
    rows = [g.to_numpy() for _, g in pd.Series(np.arange(len(d))).groupby(d["cluster"].to_numpy(), sort=True)]
    seen = stat(d)
    draws = np.empty(N_PERM)
    for k in range(N_PERM):
        z = d.iloc[np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])].copy()
        # a cluster drawn twice must stay one cluster for the base rate: the copies share kind and group, so they do
        draws[k] = stat(z)
    named = sorted(set(d["theatre"]) - {"other"})
    out = [stat(d[d["theatre"] != t]) for t in named]
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    p = min(1.0, 2 * (1 + min((draws <= 0).sum(), (draws >= 0).sum())) / (N_PERM + 1))
    flips = any(np.sign(x) != np.sign(seen) for x in out)
    return {"claim": label, "contracts": len(d), "clusters": len(rows), "named_theatres": len(named),
            "largest_theatre_share": d.loc[d["theatre"] != "other", "theatre"].value_counts(normalize=False).iloc[0] / len(d),
            "estimate": seen, "ci_low": lo, "ci_high": hi, "p": p, "left_out_lowest": min(out), "left_out_highest": max(out),
            "theatre_whose_removal_moves_it_most": named[int(np.argmax(np.abs(np.array(out) - seen)))],
            "holds_by_theatre": bool((lo > 0 or hi < 0) and not flips)}


def main() -> None:
    rng = np.random.default_rng(2026)
    s15, s18 = step("15_overpricing"), step("18_learning_or_violence")

    c, prices = s15.polymarket()
    poly = s15.read_at(c, prices, 7).merge(c[["contract_id", "question", "kind"]], on="contract_id")
    c, prices = s15.manifold()
    mani = s15.read_at(c, prices, 7).merge(c[["contract_id", "question"]], on="contract_id")
    for d in (poly, mani):
        d["theatre"] = theatre(d["question"], s18.THEATRES)
        d["cluster"] = np.where(d["theatre"] == "other", "other " + d["event"].astype(str), d["theatre"])

    rows = [
        test("A Polymarket: Brier gain over a base rate from other events (as step 05)", poly, lambda z: gain(z, "event"), rng),
        test("A Polymarket: Brier gain over a base rate from other theatres", poly, lambda z: gain(z, "cluster"), rng),
        test("B Polymarket: outcome minus price, all prices", poly, gap, rng),
        test("C Polymarket: outcome minus price, priced 50% or more", poly[poly["p"] >= 0.5], gap, rng),
        test("D Manifold: outcome minus price, all prices", mani, gap, rng),
    ]
    t = pd.DataFrame(rows)
    t.to_csv(ART / "by_theatre_tests.csv", index=False)

    share = pd.concat([d.groupby("theatre").agg(contracts=("y", "size"), events=("event", "nunique"), mean_price=("p", "mean"), came_true=("y", "mean"))
                       .assign(site=site).reset_index() for site, d in (("Polymarket", poly), ("Manifold", mani))])
    share["outcome_minus_price"] = share["came_true"] - share["mean_price"]
    share[["site", "theatre", "contracts", "events", "mean_price", "came_true", "outcome_minus_price"]].to_csv(ART / "by_theatre_shares.csv", index=False)

    pd.set_option("display.width", 250, "display.max_colwidth", 80)
    print(t.round(4).to_string(index=False), "\n")
    print(share.round(3).to_string(index=False))
    print("""
Caveats
- Coverage: about ten wars, two or three of which hold most contracts; a bootstrap over so few clusters gives intervals
  that are too narrow, so a claim that passes here is not thereby secure, while one that fails rests on dependence
  between questions about the same war.
- Coding: the theatre comes from wording rules written for step 18; questions matching none are treated as separate.
- Unobservable: dependence across wars (one actor in several of them, one news cycle) is not covered by any resampling here.""")


if __name__ == "__main__":
    main()
