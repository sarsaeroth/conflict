"""Markets step 16: the same question on Manifold (play money) and Polymarket (real money).

Step 15 found 'yes' overpriced by about 12 points on Manifold's conflict questions and not on Polymarket,
but on different questions from different years. Here only questions that ran on both are used
(data/raw/handcoded_pairs/manifold_polymarket.csv, paired by hand without sight of prices or outcomes).

Both prices are read at the same moment. The main reading, fixed before any price was looked at, is one day
after the later of the two first prices, with both still trading; three and seven days are also shown. A price
is the latest one at or before the moment, so neither site is read ahead of the other.

1. Difference: Manifold's price minus Polymarket's.
2. Accuracy: the difference in Brier score (squared error; lower is better).
3. Bias: each site's price minus the share that came true, on the same questions.

1 and 2 are tested by swapping the two sites' labels, for all questions of a cluster together (10,000 draws):
if the site made no difference, either label could have been on either price. Clusters are
the Polymarket event (ladders of deadlines, repeated Manifold questions) and, more cautiously, the topic (all
Hormuz questions together). Intervals are bootstraps over topics. Bias is given with an interval only, for the same reason.

Pairs the two sites settled differently are counted and left out of 2 and 3, since they were not the same question after all.

A second table splits step 15's result (all questions, a week after opening) by the year a question opened. It was added
after the pairs showed no difference between the sites, to ask where step 15's difference came from, so it is exploratory.
Only questions opened 180 days or more before the download and settled within 180 days are in it, whatever the year (see
same_window in step 15); the first version, of 2026-12-15, lacked that rule and made 2026 look underpriced.

Reads data/processed/contracts.csv, contracts_manifold.csv and both price files.
Writes artifacts/same_question_tests.csv, bias_by_year.csv, fig_same_question.png.
"""
from __future__ import annotations

import gzip
import importlib.util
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
MAIN = 1


def load():
    pairs = pd.read_csv(RAW / "handcoded_pairs" / "manifold_polymarket.csv", dtype=str)
    a = pd.read_csv(PROC / "contracts.csv", dtype={"contract_id": str, "event_id": str}).set_index("contract_id")
    b = pd.read_csv(PROC / "contracts_manifold.csv", dtype={"contract_id": str}).set_index("contract_id")
    ends = {m["id"]: min(m.get("resolutionTime") or 9e15, m.get("closeTime") or 9e15) / 1000
            for m in json.load(gzip.open(RAW / "manifold" / "questions.json.gz", "rt"))}
    pairs["event"] = pairs["polymarket_id"].map(a["event_id"])
    pairs["y_poly"], pairs["y_mani"] = pairs["polymarket_id"].map(a["resolved_yes"]), pairs["manifold_id"].map(b["resolved_yes"])
    pairs["end"] = np.minimum(pairs["polymarket_id"].map(a["closed_at"]).map(lambda x: pd.Timestamp(x).timestamp()), pairs["manifold_id"].map(ends))
    series = {}
    for site, col in (("polymarket", "polymarket_id"), ("manifold", "manifold_id")):
        p = pd.read_csv(RAW / site / "prices.csv.gz", dtype={"contract_id": str})
        p = p[p["contract_id"].isin(pairs[col])]
        series[site] = {k: (g["timestamp"].to_numpy(), g["price_yes"].to_numpy()) for k, g in p.groupby("contract_id", sort=True)}
    return pairs, series


def read_at(pairs: pd.DataFrame, series: dict, days: int) -> pd.DataFrame:
    rows = []
    for r in pairs.itertuples():
        s = {"poly": series["polymarket"].get(r.polymarket_id), "mani": series["manifold"].get(r.manifold_id)}
        if s["poly"] is None or s["mani"] is None:
            continue
        at = max(s["poly"][0][0], s["mani"][0][0]) + days * DAY
        if at >= r.end:
            continue
        row = r._asdict() | {"at": at}
        for site, (ts, px) in s.items():
            i = np.searchsorted(ts, at, side="right") - 1
            row[site], row[f"{site}_age"] = px[i], (at - ts[i]) / DAY
        rows.append(row)
    d = pd.DataFrame(rows)
    d["same"] = d["y_poly"] == d["y_mani"]
    return d


def swap_p(x: np.ndarray, cluster: pd.Series, rng: np.random.Generator) -> float:
    tot = pd.Series(x).groupby(cluster.to_numpy(), sort=True).sum().to_numpy()
    draws = np.abs(rng.choice([-1.0, 1.0], size=(N_PERM, len(tot))) @ tot)
    return float((1 + (draws >= abs(tot.sum()) - 1e-12).sum()) / (N_PERM + 1))


def interval(x: np.ndarray, cluster: pd.Series, rng: np.random.Generator) -> tuple[float, float]:
    g = pd.Series(x).groupby(cluster.to_numpy(), sort=True).agg(["sum", "size"]).to_numpy()
    s = g[rng.integers(0, len(g), (N_BOOT, len(g)))].sum(1)
    return tuple(np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5]))


def compare(label: str, d: pd.DataFrame, rng: np.random.Generator) -> dict:
    gap = (d["mani"] - d["poly"]).to_numpy()
    lo, hi = interval(gap, d["topic"], rng)
    out = {"sample": label, "pairs": len(d), "events": d["event"].nunique(), "topics": d["topic"].nunique(), "mean_manifold": d["mani"].mean(), "mean_polymarket": d["poly"].mean(),
           "price_gap": gap.mean(), "gap_low": lo, "gap_high": hi, "p_gap_event": swap_p(gap, d["event"], rng), "p_gap_topic": swap_p(gap, d["topic"], rng),
           "mean_abs_gap": np.abs(gap).mean(), "settled_differently": int((~d["same"]).sum())}
    s = d[d["same"]]
    y = s["y_poly"]
    err = ((s["mani"] - y) ** 2 - (s["poly"] - y) ** 2).to_numpy()
    lo, hi = interval(err, s["topic"], rng)
    out |= {"scored": len(s), "came_true": y.mean(), "brier_manifold": ((s["mani"] - y) ** 2).mean(), "brier_polymarket": ((s["poly"] - y) ** 2).mean(),
            "brier_gap": err.mean(), "brier_low": lo, "brier_high": hi, "p_brier_event": swap_p(err, s["event"], rng), "p_brier_topic": swap_p(err, s["topic"], rng)}
    for site in ("mani", "poly"):
        e = (s[site] - y).to_numpy()
        lo, hi = interval(e, s["topic"], rng)
        out |= {f"bias_{site}": e.mean(), f"bias_{site}_low": lo, f"bias_{site}_high": hi}
    return out


def by_year(rng: np.random.Generator) -> pd.DataFrame:
    spec = importlib.util.spec_from_file_location("overpricing", Path(__file__).with_name("15_overpricing.py"))
    step15 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step15)
    rows = []
    for site, (c, prices) in (("Manifold", step15.manifold()), ("Polymarket", step15.polymarket())):
        c = c[step15.same_window(c, prices)]
        d = step15.read_at(c, prices, 7).merge(c[["contract_id", "opened"]], on="contract_id")
        year = d["opened"].str[:4].astype(int)
        for label, part in (("opened 2022-2023", d[year.between(2022, 2023)]), ("opened 2024", d[year == 2024]), ("opened 2025", d[year == 2025]), ("opened 2026", d[year == 2026])):
            rows.append({"site": site, **step15.row(label, part, rng)})
    return pd.DataFrame(rows).rename(columns={"test": "period", "gap": "came_true_minus_price"})


def main() -> None:
    rng = np.random.default_rng(2026)
    pairs, series = load()
    d = read_at(pairs, series, MAIN)
    copied = d["copied_from_polymarket"] == "1"
    rows = [compare("one day after both open (main)", d, rng)]
    for days in (3, 7):
        rows.append(compare(f"{days} days after both open", read_at(pairs, series, days), rng))
    rows += [compare("main, closest wording only", d[d["match"] == "A"], rng),
             compare("main, not labelled a Polymarket copy", d[~copied], rng),
             compare("main, labelled a Polymarket copy", d[copied], rng),
             compare("main, both prices no more than a day old", d[(d["mani_age"] <= 1) & (d["poly_age"] <= 1)], rng),
             compare("main, one Manifold question per contract (earliest)", d.sort_values(["at", "manifold_id"], kind="stable").drop_duplicates("polymarket_id"), rng)]
    t = pd.DataFrame(rows)
    t.to_csv(ART / "same_question_tests.csv", index=False)

    years = by_year(rng)
    years.to_csv(ART / "bias_by_year.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.8, 5.8))
    ax.plot([0, 1], [0, 1], color="#9a9a9a", lw=1, label="same price on both")
    for y, color, label in ((1.0, "#2a6f97", "came true"), (0.0, "#bc4749", "did not")):
        g = d[d["same"] & (d["y_poly"] == y)]
        ax.scatter(g["poly"], g["mani"], s=22, color=color, alpha=0.75, label=label)
    g = d[~d["same"]]
    ax.scatter(g["poly"], g["mani"], s=26, facecolors="none", edgecolors="#555555", label="settled differently")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Polymarket price of 'yes'")
    ax.set_ylabel("Manifold price of 'yes'")
    ax.set_title("The same conflict question on both sites, a day after both opened", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(ART / "fig_same_question.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"{len(pairs)} pairs; {len(d)} with both sites trading a day after both had a price")
    print(t.round(3).T.to_string(header=False))
    print("\n", years.round(3).to_string(index=False))
    print("""
Caveats
- Coverage: questions popular enough for both sites, many of them chosen by a Manifold user because Polymarket had them. Nearly
  all concern Iran, Gaza, Taiwan and Ukraine, so the topics are few and the topic-level p-values are the safer ones.
- Coding: pairs were matched on titles, not on full rules; those settled differently show the sites did not always mean the same
  thing. Manifold's creators settle their own questions.
- By year: a year holds a few big situations (2026: the Iran war), and events inside one rise and fall together,
  so the yearly p-values are too small. A year's gap mixes traders' error with how violent that year turned out to be.
- Unobservable: Manifold traders can read Polymarket's price and copy it, so a small gap is not independent agreement. Fees and
  locked-up money affect Polymarket only.""")


if __name__ == "__main__":
    main()
