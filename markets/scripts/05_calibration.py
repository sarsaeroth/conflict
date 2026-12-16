"""Markets step 05: were conflict contracts well calibrated, and did they beat a base rate?

For each resolved, traded, in-scope contract the price of 'yes' is read at fixed points:
a week after it opened, and 30, 7 and 1 days before it closed. A price is a forecast
probability. Three questions:

1. Calibration: of contracts priced near p, did a share near p resolve yes?
2. Bias: is the average price above the share that resolved yes (the event was over-bought)?
3. Skill: is the Brier score (mean squared error; lower is better, 0.25 is a coin-flip
   forecast of 50%) better than forecasting the base rate for that kind of contract?
   The base rate for a contract is the share resolving yes among contracts of its kind in
   OTHER events, so a contract is never used to forecast itself.

Contracts in one event (the same question with a ladder of deadlines) rise and fall
together, so every interval is a bootstrap over events, not contracts (2,000 draws).

'Days before close' looks backward from a date fixed by the outcome: a contract that
resolves yes early closes early. 'A week after opening' has no such problem and is the
cleaner test; both are reported. It counts every contract still trading at that moment. (Until
2026-12-15 a contract closing within the next day was dropped. That removed 141 contracts; every
one of them priced above 30% came true, so the rule made likely events look overpriced.)

Reads data/processed/contracts.csv and data/raw/*/prices.csv.gz.
Writes data/processed/forecasts.csv, artifacts/calibration_bins.csv, calibration_scores.csv,
fig_calibration.png.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "artifacts"
DAY, N_BOOT = 86400, 2000
POINTS = {"a week after opening": ("open", 7), "30 days before close": ("close", 30), "7 days before close": ("close", 7), "1 day before close": ("close", 1)}
BINS = [0, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0001]


def forecasts() -> pd.DataFrame:
    c = pd.read_csv(PROC / "contracts.csv", dtype={"contract_id": str, "event_id": str})
    c = c[c["usable"] & (c["in_scope"] | (c["kind"] == "leader exit or coup"))].copy()
    p = pd.concat([pd.read_csv(RAW / f / "prices.csv.gz", dtype={"contract_id": str}).assign(exchange=x)
                   for f, x in (("polymarket", "Polymarket"),)])
    series = {k: (g["timestamp"].to_numpy(), g["price_yes"].to_numpy()) for k, g in p.groupby(["exchange", "contract_id"], sort=True)}
    rows = []
    for r in c.itertuples():
        s = series.get((r.exchange, r.contract_id))
        if s is None or pd.isna(r.closed):
            continue
        ts, px = s
        close = pd.Timestamp(r.closed_at).timestamp()
        first = ts[0]
        row = {"exchange": r.exchange, "contract_id": r.contract_id, "event": f"{r.exchange}:{r.event_id}", "kind": r.kind,
               "resolved_yes": r.resolved_yes, "days_open": (close - first) / DAY}
        for name, (anchor, days) in POINTS.items():
            at = first + days * DAY if anchor == "open" else close - days * DAY
            # the price must exist at that moment and the contract must still be trading
            ok = first <= at < close
            i = np.searchsorted(ts, at, side="right") - 1
            row[name] = px[i] if ok and i >= 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def boot(f: pd.DataFrame, stat, rng: np.random.Generator) -> tuple[float, float]:
    groups = [g for _, g in f.groupby("event", sort=True)]
    draws = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        draws.append(stat(pd.concat([groups[i] for i in pick])))
    return float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))


def with_base_rate(f: pd.DataFrame) -> pd.DataFrame:
    """Share resolving yes among contracts of the same kind in other events."""
    f = f.copy()
    tot = f.groupby("kind")["resolved_yes"].agg(["sum", "count"])
    own = f.groupby(["kind", "event"])["resolved_yes"].agg(["sum", "count"])
    k, e = f["kind"].to_numpy(), f["event"].to_numpy()
    s = tot.loc[k, "sum"].to_numpy() - own.loc[list(zip(k, e)), "sum"].to_numpy()
    n = tot.loc[k, "count"].to_numpy() - own.loc[list(zip(k, e)), "count"].to_numpy()
    f["base_rate"] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return f


def main() -> None:
    f = forecasts()
    f.to_csv(PROC / "forecasts.csv", index=False)
    rng = np.random.default_rng(2026)
    war = f[f["kind"] != "leader exit or coup"]
    scores, bins = [], []
    samples = [("all conflict contracts", war)] + [(k, g) for k, g in f.groupby("kind", sort=True)]
    for point in POINTS:
        for label, g in samples:
            g = with_base_rate(g.dropna(subset=[point]).rename(columns={point: "price"}))
            g = g.dropna(subset=["base_rate"])
            if g["event"].nunique() < 20:
                continue
            brier = lambda x: float(((x["price"] - x["resolved_yes"]) ** 2).mean())
            base = lambda x: float(((x["base_rate"] - x["resolved_yes"]) ** 2).mean())
            bias = lambda x: float((x["price"] - x["resolved_yes"]).mean())
            gain = lambda x: base(x) - brier(x)
            blo, bhi = boot(g, bias, rng)
            glo, ghi = boot(g, gain, rng)
            scores.append({"priced": point, "contracts_of": label, "contracts": len(g), "events": g["event"].nunique(),
                           "resolved_yes_share": g["resolved_yes"].mean(), "mean_price": g["price"].mean(),
                           "price_minus_outcome": bias(g), "bias_ci_low": blo, "bias_ci_high": bhi,
                           "brier_market": brier(g), "brier_base_rate": base(g), "market_gain": gain(g), "gain_ci_low": glo, "gain_ci_high": ghi})
        g = war.dropna(subset=[point])
        cut = pd.cut(g[point], BINS, right=False)
        b = g.groupby(cut, observed=True).agg(contracts=("resolved_yes", "size"), events=("event", "nunique"),
                                              mean_price=(point, "mean"), resolved_yes_share=("resolved_yes", "mean")).reset_index(names="price_range")
        b.insert(0, "priced", point)
        bins.append(b)
    s, b = pd.DataFrame(scores), pd.concat(bins)
    s.to_csv(ART / "calibration_scores.csv", index=False)
    b.to_csv(ART / "calibration_bins.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], color="#9a9a9a", lw=1, label="perfect calibration")
    for point, color in (("a week after opening", "#2a6f97"), ("7 days before close", "#bc4749")):
        x = b[b["priced"] == point]
        ax.plot(x["mean_price"], x["resolved_yes_share"], marker="o", color=color, label=point)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("price of 'yes'")
    ax.set_ylabel("share that resolved yes")
    ax.set_title("Conflict contracts: price against outcome", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(ART / "fig_calibration.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"{len(f)} contracts with a price history, {f['event'].nunique()} events; median days open {f['days_open'].median():.0f}")
    print(s.round(3).to_string(index=False))
    print("\n", b.round(3).to_string(index=False))
    print("""
Caveats
- Coverage: one exchange, almost all 2025-2026, dominated by the Iran, Gaza, Ukraine and
  Venezuela episodes: many contracts, few independent situations. Contracts under 10,000 in
  volume are left out.
- Coding: kinds come from wording rules (step 03). Prices are twelve-hour or daily closes,
  not what a trader could have got. The base rate uses the whole sample, including contracts
  that resolved later, so it is a slightly generous benchmark.
- Unobservable: fees, the cost of locking money up until resolution, and thin order books all
  keep a price away from a probability, most of all near 0 and 1.""")


if __name__ == "__main__":
    main()
