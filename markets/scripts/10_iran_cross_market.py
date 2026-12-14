"""Markets step 10: do different private markets tell the same story about the Iran war?

One episode, several markets that never met: the prediction exchange's contracts on
strikes, ground operations and truces involving Iran; the street price of the dollar in
Tehran; oil and gold contracts that trade round the clock; and bitcoin. If they carry the
same information, their daily moves should line up, and a market that sees it first should
lead the others by a day.

Daily series, 6 January to 13 December 2026 (the oil contract's first day onward):
- escalation index: the average one-day change in price across Polymarket contracts naming
  Iran of the kinds 'strike or attack' and 'invasion or ground operation';
- truce index: the same for 'truce or peace deal' contracts;
  (a contract counts on a day only if it was priced between 0.03 and 0.97 the day before,
  so contracts already settled in all but name do not dilute the average)
- street dollar in Tehran, oil (WTI contract), gold, bitcoin: one-day log change.

Tests: rank correlations of same-day moves; then each pair with one series lagged a day, to
see who leads. P-values are from 10,000 rotations of one series against the other, which
keeps each series' own clustering of busy days.

Reads data/processed/contracts.csv, rial_daily.csv, data/raw/polymarket/prices.csv.gz,
data/raw/crypto/*.csv.gz. Writes data/processed/iran_daily.csv, artifacts/iran_correlations.csv,
iran_lead_lag.csv, fig_iran_markets.png.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "artifacts"
START, END, N_PERM = "2026-01-06", "2026-12-13", 10_000
NAMES = {"escalation": "prediction exchange: strike and ground-operation contracts", "truce": "prediction exchange: truce contracts",
         "rial": "street dollar in Tehran", "oil": "oil, round-the-clock contract", "gold": "gold, round-the-clock contract", "bitcoin": "bitcoin"}


def exchange_index(kinds: list[str]) -> pd.Series:
    c = pd.read_csv(PROC / "contracts.csv", dtype={"contract_id": str})
    c = c[(c["exchange"] == "Polymarket") & c["usable"] & c["kind"].isin(kinds) & c["question"].str.contains(r"\bIran", case=False, regex=True)]
    p = pd.read_csv(RAW / "polymarket" / "prices.csv.gz", dtype={"contract_id": str})
    p = p[p["contract_id"].isin(set(c["contract_id"]))]
    p["day"] = pd.to_datetime(p["timestamp"], unit="s").dt.floor("D")
    wide = p.sort_values("timestamp", kind="stable").groupby(["day", "contract_id"])["price_yes"].last().unstack()
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="D"))
    prev = wide.shift(1)
    change = (wide - prev).where((prev > 0.03) & (prev < 0.97))
    out = change.mean(axis=1)
    out[change.notna().sum(axis=1) < 3] = np.nan          # an average of one or two contracts is noise
    return out


def crypto(file: str, series: str) -> pd.Series:
    d = pd.read_csv(RAW / "crypto" / file)
    d = d[d["series"] == series]
    d["day"] = pd.to_datetime(d["start"], unit="s").dt.floor("D")
    return np.log(d.sort_values("start").groupby("day")["close"].last()).diff()


def rotation_p(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    ok = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[ok], y[ok]
    obs = stats.spearmanr(x, y)[0]
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rxc, ryc = rx - rx.mean(), ry - ry.mean()
    denom = np.sqrt((rxc ** 2).sum() * (ryc ** 2).sum())
    shifts = rng.integers(1, len(x), N_PERM)
    draws = np.array([(rxc * np.roll(ryc, s)).sum() / denom for s in shifts])
    return float(obs), float((np.sum(np.abs(draws) >= abs(obs)) + 1) / (N_PERM + 1))


def main() -> None:
    rial = pd.read_csv(PROC / "rial_daily.csv", parse_dates=["date"]).set_index("date")["toman_per_usd"]
    d = pd.DataFrame({"escalation": exchange_index(["strike or attack", "invasion or ground operation"]),
                      "truce": exchange_index(["truce or peace deal"]), "rial": np.log(rial).diff(),
                      "oil": crypto("hyperliquid_4h.csv.gz", "xyz:CL"), "gold": crypto("hyperliquid_4h.csv.gz", "xyz:GOLD"),
                      "bitcoin": crypto("binance_1h.csv.gz", "BTCUSDT")}).loc[START:END]
    d.index.name = "date"
    d.to_csv(PROC / "iran_daily.csv")
    rng = np.random.default_rng(2026)
    cols = list(d.columns)
    same, lag = [], []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r, p = rotation_p(d[a].to_numpy(), d[b].to_numpy(), rng)
            same.append({"series_a": NAMES[a], "series_b": NAMES[b], "days": int((d[a].notna() & d[b].notna()).sum()), "rank_correlation": r, "p_rotation": p})
        for b in cols:
            if a == b:
                continue
            r, p = rotation_p(d[a].shift(1).to_numpy(), d[b].to_numpy(), rng)
            lag.append({"yesterday": NAMES[a], "today": NAMES[b], "rank_correlation": r, "p_rotation": p})
    s, l = pd.DataFrame(same), pd.DataFrame(lag)
    s.to_csv(ART / "iran_correlations.csv", index=False)
    l.to_csv(ART / "iran_lead_lag.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    lvl = pd.DataFrame({"street dollar in Tehran": np.exp(d["rial"].fillna(0).cumsum()), "oil": np.exp(d["oil"].fillna(0).cumsum()),
                        "gold": np.exp(d["gold"].fillna(0).cumsum())})
    for name, color in (("street dollar in Tehran", "#bc4749"), ("oil", "#2a6f97"), ("gold", "#c9a227")):
        ax.plot(lvl.index, lvl[name], color=color, lw=1.2, label=name)
    ax.axvline(pd.Timestamp("2026-02-28"), color="#555555", lw=0.8, ls="--")
    ax.set_ylim(0, 2.5)
    ax.set_ylabel("level, 6 January 2026 = 1")
    ax.set_title("Three private markets through the 2026 Iran war (dashed: strikes begin, 28 February)", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(ART / "fig_iran_markets.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(d.notna().sum().rename("days with data").to_string())
    print("\nsame-day moves\n", s.round(3).to_string(index=False))
    print("\none series a day ahead of the other (|correlation| of 0.12 or more shown)\n", l[l["rank_correlation"].abs() >= 0.12].round(3).to_string(index=False))
    print("""
Caveats
- Coverage: one war, eleven months. Whatever holds here is a fact about this episode.
- Coding: days are UTC for the exchange, oil, gold and bitcoin, but the Tehran quote is taken
  in the local afternoon, so 'same day' is offset by several hours and a one-day lead can be
  a timing artefact in either direction. The exchange indices average whichever contracts
  were open, so their composition changes from week to week.
- Unobservable: oil, gold and bitcoin move for reasons that have nothing to do with Iran; the
  street rate also carries inflation and sanctions news.""")


if __name__ == "__main__":
    main()
