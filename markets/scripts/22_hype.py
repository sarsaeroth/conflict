"""Markets step 22: does news coverage or public attention go with overpriced conflict questions?

Step 20: Manifold overpriced questions on Ukraine and Gaza every year from 2022 to 2025 and priced Iran about right. One idea is
hype: people overrate whatever is being talked about. Error = outcome minus price a week after opening, so hype predicts that
more coverage goes with a MORE NEGATIVE error, beyond what the fighting itself explains.

Coverage: share of all GDELT articles that day that are about the theatre, averaged over the 7 full days before the price was read, in logs.
Attention: Wikipedia views of a fixed basket of articles, same days, over the basket's own October-December 2021 level, in logs.
Real events: log(UCDP events + 1) over the same days.

Tests, fixed before coverage was set against prices (rows marked 'added' came later):
1. Hype: error on coverage, holding real events, a constant per theatre and per site. So wars are compared with themselves.
2. Type of news: coverage of the question's own kind (force for escalation, talks and ceasefires for calm) and of the other kind, together.
3. Timing: the average daily change in price of a theatre's open questions against the daily change in coverage of their own kind,
   from three days earlier to three days later.
4. The gap between wars on Manifold (Iran against Ukraine and Gaza): how much the slope from test 1, which is estimated inside wars,
   predicts from the difference in coverage. A slope fitted to the three wars' averages would prove nothing, so it is not used.

P-values for 1 to 3 rotate all theatres' daily coverage in time by one random offset (10,000 draws), which keeps its slow swings. Intervals, and the
p-value for 4, resample theatre-quarters (2,000 draws).

Added after a first look: windows of 3 and 14 days, no control for real events, test 2 with the yearly trend held, and test 3 by site and
without Iran, whose wars of 2025 and 2026 hold the largest jumps.

Reads steps 15, 18, 20 and data/processed/ (coverage, attention, ucdp). Writes artifacts/hype_tests.csv, hype_timing.csv, hype_by_theatre.csv, fig_hype.png, fig_hype_timing.png.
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
PROC, ART = ROOT / "data" / "processed", ROOT / "artifacts"
N_PERM, DAY, WEEK, LAGS = 10_000, 86400, 7, range(-3, 4)
SERIES = ["coverage", "force", "calm", "attention", "events"]


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


step20 = load("traders", "20_same_traders.py")
step15 = load("overpricing", "15_overpricing.py")


def daily() -> dict[str, pd.DataFrame]:
    """Day by theatre tables. Days GDELT lacks stay empty."""
    c = pd.read_csv(PROC / "coverage_theatre_days.csv")
    days = pd.date_range(c["day"].min(), c["day"].max()).strftime("%Y-%m-%d")
    out = {}
    for name, col in (("coverage", "articles"), ("force", "force_articles"), ("calm", "calm_articles")):
        out[name] = c.assign(v=c[col] / c["all_articles"]).pivot(index="day", columns="theatre", values="v").reindex(days)
    a = pd.read_csv(PROC / "attention_theatre_days.csv").pivot(index="day", columns="theatre", values="views").reindex(days)
    out["attention"] = a / a.loc[:"2021-12-31"].mean()
    out["events"] = pd.read_csv(PROC / "ucdp_theatre_days.csv").pivot(index="day", columns="theatre", values="events").reindex(days)
    return {k: v[out["coverage"].columns] for k, v in out.items()}


def week_before(t: dict[str, pd.DataFrame], window: int = WEEK) -> dict[str, pd.DataFrame]:
    """For each day, the log of the average over the 7 full days before it (at least 4 of them present)."""
    out = {}
    for k, v in t.items():
        m = v.shift(1).rolling(window, min_periods=window // 2 + 1).mean()
        out[k] = np.log(m * window + 1) if k == "events" else np.log(m + (1e-5 if k != "attention" else 0))
    return out


def basis(z: np.ndarray) -> np.ndarray:
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    return u[:, s > 1e-9 * s[0]]


def coefs(x: np.ndarray, y: np.ndarray, q: np.ndarray) -> np.ndarray:
    x = x - q @ (q.T @ x)
    return np.linalg.lstsq(x, y - q @ (q.T @ y), rcond=None)[0]


def controls(d: pd.DataFrame, extra: list[str] = (), events: bool = True) -> np.ndarray:
    z = [np.ones((len(d), 1)), pd.get_dummies(d["theatre"]).to_numpy(float), pd.get_dummies(d["site"]).to_numpy(float), d[[*(["events"] if events else []), *extra]].to_numpy(float)]
    return np.column_stack(z)


def regress(label: str, d: pd.DataFrame, w: dict[str, pd.DataFrame], names: list[str], rng: np.random.Generator, extra: list[str] = (), contrast: np.ndarray | None = None, events: bool = True) -> list[dict]:
    """names: series to test. 'own' and 'other' pick force or calm by the direction of the question."""
    d = d.dropna(subset=names).reset_index(drop=True)
    y, z = d["resid"].to_numpy(), controls(d, extra, events)
    first = next(iter(w.values()))
    start = first.index.get_loc("2022-01-01")
    full = {k: v.ffill().to_numpy()[start:] for k, v in w.items()}
    col, row = first.columns.get_indexer(d["theatre"]), first.index.get_indexer(d["day"]) - start
    esc = (d["direction"] == "escalation").to_numpy()

    def at(r: np.ndarray) -> np.ndarray:
        pick = {"own": lambda: np.where(esc, full["force"][r, col], full["calm"][r, col]), "other": lambda: np.where(esc, full["calm"][r, col], full["force"][r, col])}
        return np.column_stack([pick[n]() if n in pick else full[n][r, col] for n in names])
    q = basis(z)
    seen = coefs(d[names].to_numpy(float), y, q)
    n = len(full["coverage"])
    null = np.array([coefs(at((row + k) % n), y, q) for k in rng.integers(30, n - 30, N_PERM)])
    code, m = step20.draws(d["cluster"], rng)
    boot = []
    for r in m:
        s = np.sqrt(r[code].astype(float))
        keep = s > 0
        boot.append(coefs(d[names].to_numpy(float)[keep] * s[keep, None], y[keep] * s[keep], basis(z[keep] * s[keep, None])))
    boot = np.array(boot)
    if contrast is not None:
        seen, null, boot = np.append(seen, seen @ contrast), np.column_stack([null, null @ contrast]), np.column_stack([boot, boot @ contrast])
        names = [*names, "own minus other"]
    return [{"test": f"{label}: {k}", "questions": len(d), "theatre_quarters": code.max() + 1, "estimate": seen[j], "ci_low": np.percentile(boot[:, j], 2.5), "ci_high": np.percentile(boot[:, j], 97.5),
             "p": (1 + (np.abs(null[:, j] - null[:, j].mean()) >= abs(seen[j] - null[:, j].mean()) - 1e-12).sum()) / (N_PERM + 1)} for j, k in enumerate(names)]


def price_changes(d: pd.DataFrame, days: pd.Index) -> pd.DataFrame:
    """Average daily change in price of open questions, by theatre and direction. The day a question closes is left out."""
    rows = []
    for site, (c, p) in (("Manifold", step15.manifold()), ("Polymarket", step15.polymarket())):
        want = d[d["site"] == site].set_index("contract_id")
        close = c.set_index("contract_id")["close"]
        ends = np.array([pd.Timestamp(x).timestamp() for x in days]) + DAY
        for cid, g in p[p["contract_id"].isin(want.index)].groupby("contract_id", sort=True):
            ts, px = g["timestamp"].to_numpy(), g["price"].to_numpy()
            ok = np.flatnonzero((ends >= ts[0] + DAY) & (ends < close[cid]))
            if len(ok) < 3:
                continue
            v = px[np.searchsorted(ts, ends[ok], side="right") - 1]
            rows.append(pd.DataFrame({"day": days[ok[1:]], "theatre": want.at[cid, "theatre"], "direction": want.at[cid, "direction"], "move": np.diff(v)}))
    g = pd.concat(rows).groupby(["theatre", "direction", "day"])["move"].agg(["mean", "size"]).reset_index()
    return g[g["size"] >= 3].reset_index(drop=True)


def timing(d: pd.DataFrame, t: dict[str, pd.DataFrame], rng: np.random.Generator) -> pd.DataFrame:
    days, cols = t["coverage"].index, t["coverage"].columns
    g = price_changes(d, days)
    weekday = pd.to_datetime(days).dayofweek
    change = []
    for k in ("force", "calm"):
        c = np.log(t[k] + 1e-5).diff()
        c = c - c.groupby(weekday).transform("mean")
        change.append(c.to_numpy())
    x = np.stack(change)                                              # kind x day x theatre
    kind, col, row = (g["direction"] == "calm").to_numpy(int), cols.get_indexer(g["theatre"]), days.get_indexer(g["day"])
    y, wt = g["mean"].to_numpy(), np.sqrt(g["size"].to_numpy())
    n = len(days)

    def corr(shift: int) -> np.ndarray:
        out = []
        for k in LAGS:
            v = x[kind, (row + k + shift) % n, col]
            ok = ~np.isnan(v)
            a, b, w = v[ok], y[ok], wt[ok]
            a, b = a - np.average(a, weights=w), b - np.average(b, weights=w)
            out.append((w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum()))
        return np.array(out)
    seen = corr(0)
    null = np.array([corr(s) for s in rng.integers(30, n - 30, 2000)])
    return pd.DataFrame({"days_coverage_after_price": list(LAGS), "theatre_days": len(g), "correlation": seen, "null_low": np.percentile(null, 2.5, axis=0), "null_high": np.percentile(null, 97.5, axis=0),
                         "p": [(1 + (np.abs(null[:, j]) >= abs(s)).sum()) / 2001 for j, s in enumerate(seen)],
                         "p_all_lags": [(1 + (np.abs(null).max(1) >= abs(s)).sum()) / 2001 for s in seen]})


def gap(d: pd.DataFrame, name: str, rng: np.random.Generator) -> list[dict]:
    d = d[d[name].notna()].reset_index(drop=True)
    code, m = step20.draws(d["cluster"], rng)
    mani = (d["site"] == "Manifold").to_numpy()
    iran, rest = mani & (d["theatre"] == "iran").to_numpy(), mani & d["theatre"].isin(["ukraine", "gaza"]).to_numpy()
    y, x, z = d["resid"].to_numpy(), d[name].to_numpy(float), controls(d)

    def stat(w: np.ndarray) -> np.ndarray:
        s = np.sqrt(w)
        b = coefs(x[:, None] * s[:, None], y * s, basis(z * s[:, None]))[0]
        mean = lambda v, k: np.average(v[k], weights=w[k])
        return np.array([mean(y, iran) - mean(y, rest), mean(x, iran) - mean(x, rest), b * (mean(x, iran) - mean(x, rest))])
    seen = stat(np.ones(len(d)))
    boot = np.array([stat(r[code].astype(float)) for r in m if r[code][iran].any() and r[code][rest].any()])
    return [{"test": f"4 Manifold, Iran minus Ukraine and Gaza: {k}", "questions": int(iran.sum() + rest.sum()), "theatre_quarters": code.max() + 1, "estimate": seen[j], "ci_low": np.percentile(boot[:, j], 2.5),
             "ci_high": np.percentile(boot[:, j], 97.5), "p": min(1.0, 2 * (1 + min((boot[:, j] <= 0).sum(), (boot[:, j] >= 0).sum())) / (len(boot) + 1))}
            for j, k in enumerate(("error", f"log {name}", f"error predicted from {name}"))]


def main() -> None:
    rng = np.random.default_rng(2026)
    t = daily()
    w = week_before(t)
    d = step20.both_sites()
    d = d[d["theatre"].isin(t["coverage"].columns)].reset_index(drop=True)
    for k in SERIES:
        d[k] = w[k].to_numpy()[w[k].index.get_indexer(d["day"]), w[k].columns.get_indexer(d["theatre"])]
    esc = d["direction"] == "escalation"
    d["own"], d["other"] = np.where(esc, d["force"], d["calm"]), np.where(esc, d["calm"], d["force"])
    d["year_trend"] = d["time"] - 2024
    print(f"{len(d)} questions in {d['theatre'].nunique()} theatres; {d['coverage'].isna().sum()} without coverage, {d['events'].isna().sum()} without event counts")
    d = d[d["events"].notna()].reset_index(drop=True)

    def attach(x: pd.DataFrame, w: dict[str, pd.DataFrame]) -> pd.DataFrame:
        return x.assign(**{k: w[k].to_numpy()[w[k].index.get_indexer(x["day"]), w[k].columns.get_indexer(x["theatre"])] for k in SERIES})

    rows = []
    for name in ("coverage", "attention"):
        rows += regress("1 both sites", d, w, [name], rng)
        rows += regress("1 both sites, yearly trend held", d, w, [name], rng, ["year_trend"])
        for site in ("Manifold", "Polymarket"):
            rows += regress(f"1 {site}", d[d["site"] == site], w, [name], rng)
    for label, part in (("both sites", d), ("Manifold", d[d["site"] == "Manifold"]), ("Polymarket", d[d["site"] == "Polymarket"])):
        rows += regress(f"2 {label}", part, w, ["own", "other"], rng, contrast=np.array([1.0, -1.0]))
    rows += regress("added: 2 both sites, yearly trend held", d, w, ["own", "other"], rng, ["year_trend"], np.array([1.0, -1.0]))
    rows += regress("added: 1 both sites, real events not held", d, w, ["coverage"], rng, events=False)
    for window in (3, 14):
        wide = week_before(t, window)
        rows += regress(f"added: 1 both sites, {window} days", attach(d, wide), wide, ["coverage"], rng)
    for name in ("coverage", "attention"):
        rows += gap(d, name, rng)
    r = pd.DataFrame(rows)
    r.to_csv(ART / "hype_tests.csv", index=False)
    lag = pd.concat([timing(x, t, rng).assign(sample=k) for k, x in (("both sites", d), ("added: Manifold", d[d["site"] == "Manifold"]), ("added: Polymarket", d[d["site"] == "Polymarket"]),
                                                                    ("added: without Iran", d[d["theatre"] != "iran"]))])
    lag.to_csv(ART / "hype_timing.csv", index=False)
    d.groupby(["site", "theatre"]).agg(questions=("y", "size"), error=("resid", "mean"), share_of_all_articles=("coverage", lambda v: np.exp(v.mean())), attention_over_2021=("attention", lambda v: np.exp(v.mean())),
                                       events_a_week=("events", lambda v: np.exp(v.mean()) - 1)).reset_index().to_csv(ART / "hype_by_theatre.csv", index=False)

    z = lag[lag["sample"] == "both sites"]
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.fill_between(z["days_coverage_after_price"], z["null_low"], z["null_high"], color="#d9d9d9", label="expected by luck (95%)")
    ax.plot(z["days_coverage_after_price"], z["correlation"], "o-", color="#2a6f97", label="price change against coverage change")
    ax.axhline(0, color="#9a9a9a", lw=1)
    ax.set_ylim(-0.3, 0.3)
    ax.set_xticks(list(LAGS), ["3 days\nbefore", "2 before", "1 before", "same day", "1 after", "2 after", "3 days\nafter"])
    ax.set_xlabel("when coverage changed, relative to the price")
    ax.set_ylabel("correlation")
    ax.set_title("Coverage moves with prices and the day after them, not before", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(ART / "fig_hype_timing.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    f = d[d["coverage"].notna()].copy()
    f["extra"] = f["coverage"] - f.groupby("theatre")["coverage"].transform("mean")
    f["third"] = pd.qcut(f["extra"], 3, labels=False)
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for site, color, off in (("Manifold", "#bc4749", -0.05), ("Polymarket", "#2a6f97", 0.05)):
        v = []
        for k, q in f[f["site"] == site].groupby("third"):
            code, m = step20.draws(q["cluster"], rng)
            num, den = np.bincount(code, q["resid"]), np.bincount(code)
            v.append((k, q["resid"].mean(), *np.percentile((m @ num) / (m @ den), [2.5, 97.5])))
        v = np.array(v)
        ax.errorbar(v[:, 0] + off, v[:, 1], yerr=[v[:, 1] - v[:, 2], v[:, 3] - v[:, 1]], fmt="o-", color=color, capsize=3, label=site)
    ax.axhline(0, color="#9a9a9a", lw=1)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xticks([0, 1, 2], ["least", "middle", "most"])
    ax.set_xlabel("news coverage that week, against the same conflict's average")
    ax.set_ylabel("share that came true minus price")
    ax.set_title("Error by how heavily the conflict was covered (95% interval over theatre-quarters)", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(ART / "fig_hype.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(r.round(4).to_string(index=False), "\n")
    print(lag.round(4).to_string(index=False), "\n")
    print(pd.read_csv(ART / "hype_by_theatre.csv").round(4).to_string(index=False))
    print("""
Caveats
- Coverage: GDELT has no files for 14 June to 1 July 2025, most of the Israel-Iran war of that month, so 61 questions drop out (attention has no
  such hole). It reads news sites, mostly in English, not broadcasts or social media. The Wikipedia basket is English only.
- Coding: GDELT's events are coded by machine and contain errors; a theatre is any article with an event there or involving its state.
- Unobservable: what traders actually read. Coverage, prices and the choice of what to ask all answer the same events, so even a clear link would
  not show that news moved prices. A price reading can be up to a day old, which blurs the timing test.""")


if __name__ == "__main__":
    main()
