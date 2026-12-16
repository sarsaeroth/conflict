"""Markets step 15: are likely-looking conflict events overpriced?

Polymarket contracts priced at 70-85% a week after opening came true less often than that
(step 05). The band was noticed after looking at eight of them, so the gap is tested three ways:

1. Every band at once. If prices were right, each contract would come true with a chance equal to its price.
   That is simulated 10,000 times. Contracts in one event share one random draw, so a ladder of deadlines comes
   true together: the strongest dependence possible, which makes the test cautious. Each simulation
   keeps the most extreme band, so the corrected p-value asks how often the worst of
   the bands would look this far off by luck.
2. Without choosing a band: all contracts at 50% or more, and the slope of (outcome - price)
   on the log-odds of the price (negative: high prices too high and low prices too low, the
   "favourite" side overpriced; positive: the usual favourite-longshot bias).
3. Elsewhere: the same band on Manifold's conflict questions (play money) and the Good Judgment
   Project's markets (all subjects, because only about five of its conflict questions were priced above
   50%). These did not suggest the band, so they are the fair check, though Manifold lists
   some of the same events as Polymarket. Opinion cannot be used: one of its 50 resolved conflict
   contracts has a price series reaching back a week before it resolved.

Also on Polymarket: other reading times (1, 3, 14 days), prices no more than a day old, only contracts
whose scheduled end had passed by the download (a contract can come true early but cannot fail early, so
recent long-dated ones lean to yes), each event given equal weight, and each event left out in turn.

Reads data/processed/ (contracts, contracts_manifold, gjp_forecasts) and data/raw/*/prices.csv.gz.
Writes artifacts/overpricing_bands.csv, overpricing_tests.csv, fig_overpricing.png.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "artifacts"
DAY, N_PERM, N_BOOT = 86400, 10_000, 2000
SNAPSHOT, WINDOW = "2026-12-14", 180
BINS = [0, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0001]
LABELS = ["0-5%", "5-15%", "15-30%", "30-50%", "50-70%", "70-85%", "85-95%", "95-100%"]
PICKED = "70-85%"


def read_at(c: pd.DataFrame, prices: pd.DataFrame, days: float) -> pd.DataFrame:
    """Price `days` after the first one, for contracts still trading then (c has contract_id, event, resolved_yes, close)."""
    series = {k: (g["timestamp"].to_numpy(), g["price"].to_numpy()) for k, g in prices.groupby("contract_id", sort=True)}
    rows = []
    for r in c.itertuples():
        if r.contract_id not in series:
            continue
        ts, px = series[r.contract_id]
        at = ts[0] + days * DAY
        if at >= r.close:
            continue
        i = np.searchsorted(ts, at, side="right") - 1
        rows.append((r.contract_id, r.event, r.resolved_yes, r.deadline, px[i], (at - ts[i]) / DAY))
    return pd.DataFrame(rows, columns=["contract_id", "event", "y", "deadline", "p", "age"])


def same_window(c: pd.DataFrame, prices: pd.DataFrame) -> pd.Series:
    """Opened at least WINDOW days before the download AND settled within WINDOW days: the same rule for every year.

    Only settled contracts were downloaded. A recent one can settle early as yes but must wait for its deadline to
    settle as no, so without this rule the latest year looks too full of events that came true.
    """
    opened = c["contract_id"].map(prices.groupby("contract_id")["timestamp"].min())
    return (opened + WINDOW * DAY <= pd.Timestamp(SNAPSHOT).timestamp()) & (c["close"] - opened <= WINDOW * DAY)


def polymarket():
    c = pd.read_csv(PROC / "contracts.csv", dtype={"contract_id": str, "event_id": str})
    c = c[c["usable"] & c["in_scope"]].copy()
    c["close"] = [pd.Timestamp(x).timestamp() for x in c["closed_at"]]
    c["event"] = c["event_id"]
    p = pd.read_csv(RAW / "polymarket" / "prices.csv.gz", dtype={"contract_id": str}).rename(columns={"price_yes": "price"})
    return c, p


def manifold():
    c = pd.read_csv(PROC / "contracts_manifold.csv", dtype={"contract_id": str})
    c = c[c["usable"] & c["in_scope"]].copy()
    raw = {m["id"]: min(m.get("resolutionTime") or 9e15, m.get("closeTime") or 9e15) / 1000 for m in json.load(gzip.open(RAW / "manifold" / "questions.json.gz", "rt"))}
    c["close"], c["event"], c["deadline"] = c["contract_id"].map(raw), c["contract_id"], ""
    p = pd.read_csv(RAW / "manifold" / "prices.csv.gz", dtype={"contract_id": str}).rename(columns={"price_yes": "price"})
    return c, p


def band(d: pd.DataFrame) -> pd.Series:
    return pd.cut(d["p"], BINS, right=False, labels=LABELS)


def simulate(d: pd.DataFrame, weights: np.ndarray, rng: np.random.Generator):
    """weights: contracts x tests. Returns the gap detectable with 80% power, p for each test alone, and p for the largest of them."""
    ev = pd.factorize(d["event"], sort=True)[0]
    p = d["p"].to_numpy()
    seen = (d["y"].to_numpy() - p) @ weights
    null = np.empty((N_PERM, weights.shape[1]))
    for k in range(N_PERM):
        null[k] = ((rng.random(ev.max() + 1)[ev] < p) - p) @ weights
    sd = null.std(0)
    draws, z = np.abs(null / sd), np.abs(seen / sd) - 1e-9
    alone = (1 + (draws >= z).sum(0)) / (N_PERM + 1)
    worst = (1 + (draws.max(1)[:, None] >= z).sum(0)) / (N_PERM + 1)
    return 2.8 * sd / weights.sum(0), alone, worst


def interval(d: pd.DataFrame, rng: np.random.Generator) -> tuple[float, float]:
    """Bootstrap over events of mean(outcome - price)."""
    g = (d["y"] - d["p"]).groupby(d["event"], sort=True).agg(["sum", "size"]).to_numpy()
    pick = rng.integers(0, len(g), (N_BOOT, len(g)))
    s = g[pick].sum(1)
    return tuple(np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5]))


def row(label: str, d: pd.DataFrame, rng: np.random.Generator) -> dict:
    detect, alone, _ = simulate(d, np.ones((len(d), 1)), rng)
    lo, hi = interval(d, rng)
    return {"test": label, "contracts": len(d), "events": d["event"].nunique(), "mean_price": d["p"].mean(), "came_true": d["y"].mean(),
            "gap": (d["y"] - d["p"]).mean(), "ci_low": lo, "ci_high": hi, "p": alone[0], "detectable_gap": detect[0]}


def main() -> None:
    rng = np.random.default_rng(2026)
    c, prices = polymarket()
    poly = read_at(c, prices, 7)
    venues = {"Polymarket": poly, "Manifold": read_at(*manifold(), 7)}
    g = pd.read_csv(PROC / "gjp_forecasts.csv")
    g = g.dropna(subset=["market, ordinary, a week after opening"])
    venues["Good Judgment Project, all subjects"] = pd.DataFrame({"contract_id": g["ifp_id"], "event": g["ifp_id"], "y": g["resolved_yes"], "deadline": "",
                                                    "p": g["market, ordinary, a week after opening"], "age": 0.0})

    bands = []
    for name, d in venues.items():
        b = band(d)
        use = [x for x in LABELS if d.loc[b == x, "event"].nunique() >= 5]
        _, alone, worst = simulate(d, np.column_stack([(b == x).to_numpy(float) for x in use]), rng)
        for j, x in enumerate(use):
            r = row(x, d[b == x], rng)
            bands.append({"venue": name, "band": r.pop("test"), **r, "p": alone[j], "p_all_bands": worst[j]})
    bands = pd.DataFrame(bands)
    bands.to_csv(ART / "overpricing_bands.csv", index=False)

    rows = []
    for name, d in venues.items():
        for label, part in ((f"priced {PICKED}", d[band(d) == PICKED]), ("priced 50% or more", d[d["p"] >= 0.5]), ("priced under 50%", d[d["p"] < 0.5]), ("all prices", d)):
            if part["event"].nunique() >= 5:
                rows.append({"venue": name, **row(label, part, rng)})
        x = np.log(d["p"].clip(0.01, 0.99) / (1 - d["p"].clip(0.01, 0.99))).to_numpy()
        x = x - x.mean()
        _, alone, _ = simulate(d, x[:, None], rng)
        rows.append({"venue": name, "test": "slope of (outcome - price) on log-odds", "contracts": len(d), "events": d["event"].nunique(),
                     "gap": float((x * (d["y"] - d["p"])).sum() / (x ** 2).sum()), "p": alone[0]})
    pick = poly[band(poly) == PICKED]
    for days in (1, 3, 14):
        d = read_at(c, prices, days)
        rows.append({"venue": "Polymarket", **row(f"{PICKED}, read {days} days after opening", d[band(d) == PICKED], rng)})
    rows.append({"venue": "Polymarket", **row(f"{PICKED}, price no more than a day old", pick[pick["age"] <= 1], rng)})
    rows.append({"venue": "Polymarket", **row(f"{PICKED}, scheduled end before the download", pick[(pick["deadline"] != "") & (pick["deadline"] < SNAPSHOT)], rng)})
    rows.append({"venue": "Polymarket", **row("all prices, scheduled end before the download", poly[(poly["deadline"].fillna("") != "") & (poly["deadline"] < SNAPSHOT)], rng)})
    each = 1 / pick.groupby("event")["y"].transform("size").to_numpy()
    _, alone, _ = simulate(pick, each[:, None], rng)
    rows.append({"venue": "Polymarket", "test": f"{PICKED}, each event given equal weight", "contracts": len(pick), "events": pick["event"].nunique(),
                 "mean_price": np.average(pick["p"], weights=each), "came_true": np.average(pick["y"], weights=each),
                 "gap": np.average(pick["y"] - pick["p"], weights=each), "p": alone[0]})
    gaps = [(pick.loc[pick["event"] != e, "y"] - pick.loc[pick["event"] != e, "p"]).mean() for e in sorted(pick["event"].unique())]
    t = pd.DataFrame(rows)
    t.to_csv(ART / "overpricing_tests.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], color="#9a9a9a", lw=1, label="price equals share that came true")
    b = bands[bands["venue"] == "Polymarket"]
    ax.errorbar(b["mean_price"], b["came_true"], yerr=[b["gap"] - b["ci_low"], b["ci_high"] - b["gap"]], fmt="o-", color="#2a6f97", capsize=3, lw=1.2,
                label="Polymarket (95% interval over events)")
    b = bands[bands["venue"] == "Manifold"]
    ax.plot(b["mean_price"], b["came_true"], marker="s", ls="--", lw=1, color="#bc4749", label="Manifold (play money)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("price of 'yes' a week after opening")
    ax.set_ylabel("share that came true")
    ax.set_title("Conflict contracts: price against outcome", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(ART / "fig_overpricing.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    pd.set_option("display.width", 220)
    print(bands.round(3).to_string(index=False), "\n")
    print(t.round(3).to_string(index=False))
    print(f"\nPolymarket {PICKED}, leaving out one event at a time: gap from {min(gaps):+.3f} to {max(gaps):+.3f}")
    print("""
Caveats
- Coverage: Polymarket conflict contracts are nearly all from 2025-2026 and from a few wars, so separate events are not
  fully independent and the p-values are, if anything, too small. Contracts under 10,000 in volume are left out, and
  volume is known only at the end. Manifold shares some events with Polymarket.
- Coding: kinds of contract come from wording rules (step 03). Prices are twelve-hour or daily readings, and some are days old.
- Unobservable: fees, order-book depth and the cost of tying money up, so a gap here is not a profit anyone could have made.""")


if __name__ == "__main__":
    main()
