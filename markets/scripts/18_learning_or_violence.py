"""Markets step 18: did forecasters learn, or did the world get more violent?

Step 16: conflict questions opened in 2022-2024 came true less often than priced, and by 2026 that gap had gone.
Two explanations predict different things:

- A more violent world: questions about escalation (a strike, an invasion, ground taken) come true more than priced,
  and questions about calm (a ceasefire, a withdrawal, a war ending) come true LESS than priced.
- Learning (people stop overpaying for 'yes'): both kinds improve, and they do so where violence did not change.

Tests, fixed before the results were seen:
1. The yearly trend in (outcome - price) for escalation and for calm questions, and the difference between the two.
2. Surprise: does (outcome - price) follow the change in real events in that theatre (UCDP, step 17), measured as the log of
   events in the 30 days after the price was read over the rate in the 90 days before? Windows are the same for every question,
   so an early end cannot shape them. Null: each theatre's daily series of changes is rotated in time by a common random offset
   (10,000 draws), which keeps its slow swings.
3. The yearly trend again, holding that change fixed.
Only settled questions were downloaded, and a recent one can settle early as yes but must wait for its deadline to settle as
no. That alone would lift the latest year for BOTH kinds of question. So the tests use one rule for every year: opened at least 180 days
before the download and settled within 180 days. This rule was added after a first look, when that artefact was found; the tests
without it are kept as rows marked 0. Rows marked 4 check Polymarket another way: every contract whose scheduled end had passed by
the download, holding the time left to that end fixed.

Trends are least squares with a constant for each site. Intervals and p-values for 1 and 3 resample theatre-quarters
(2,000 draws), since questions on one war in one season share their fate.

Reads the step 15 readings (both sites, a week after opening) and data/processed/ucdp_theatre_days.csv.
Writes artifacts/learning_by_year.csv, learning_tests.csv, fig_learning_or_violence.png.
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
N_PERM, N_BOOT, DAY = 10_000, 2000, 86400
BEFORE, AFTER = 90, 30
THEATRES = [("lebanon", r"leban|hezbollah|beirut|litani"), ("iran", r"\biran|tehran|khamenei|hormuz|fordow|natanz|kharg|irgc"),
            ("yemen", r"yemen|houthi|red sea|bab el|bab al"), ("ukraine", r"ukrain|russia|putin|zelensk|crimea|kyiv|kherson|bakhmut|pokrovsk|donetsk|kursk"),
            ("gaza", r"gaza|hamas|israel|rafah|palestin|west bank|idf"), ("taiwan", r"taiwan"), ("india_pakistan", r"india.*pakistan|pakistan.*india|kashmir"),
            ("korea", r"korea|kim jong"), ("venezuela", r"venezuela|maduro|drug boat|cartel"), ("syria", r"syria|assad")]
UNCLEAR = r"ships? transit|\btransits?\b|escort|mou negotiations|^odds of|less than|fewer than|\bnpt\b|\bwto\b|warships|be no hormuz|senate|marathon|withdraw support|year end"
BROKEN = r"ceasefire.*(broken|cancel|breakdown|collapse|violat)|(break|end|cancel|violate)s?\b.*ceasefire"
CALM = r"cease-?fire|truce|peace|withdraw|(?<!year-)\bend(s|ed)?\b(?! of)|end of military|end of the war|returns? to normal|lifted|reopen|\bdeal\b|agree|unrestricted|negotiat"


def direction(q: pd.Series) -> np.ndarray:
    m = [q.str.contains(f"(?:{r})", case=False) for r in (UNCLEAR, BROKEN, CALM)]
    return np.select(m, ["unclear", "escalation", "calm"], "escalation")


def load() -> pd.DataFrame:
    spec = importlib.util.spec_from_file_location("overpricing", Path(__file__).with_name("15_overpricing.py"))
    step15 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step15)
    out = []
    for site, (c, prices) in (("Manifold", step15.manifold()), ("Polymarket", step15.polymarket())):
        d = step15.read_at(c, prices, 7).merge(c[["contract_id", "question"]], on="contract_id")
        d["fair"] = d["contract_id"].map(step15.same_window(c, prices).set_axis(c["contract_id"])).astype(bool)
        d["at"] = d["contract_id"].map(prices.groupby("contract_id")["timestamp"].min()) + 7 * DAY
        out.append(d.assign(site=site))
    d = pd.concat(out, ignore_index=True)
    d["theatre"] = np.select([d["question"].str.contains(r, case=False) for _, r in THEATRES], [n for n, _ in THEATRES], "other")
    d["direction"] = direction(d["question"])
    when = pd.to_datetime(d["at"], unit="s")
    d["day"], d["year"] = when.dt.strftime("%Y-%m-%d"), when.dt.year
    d["time"] = when.dt.year + (when.dt.dayofyear - 1) / 365.25
    d["cluster"] = d["theatre"] + " " + when.dt.to_period("Q").astype(str)
    d["resid"] = d["y"] - d["p"]
    return d[(d["direction"] != "unclear") & (d["year"] >= 2022)].reset_index(drop=True)


def change_series() -> pd.DataFrame:
    """One column a theatre, one row a day: log of events a month after that day over events a month before it."""
    w = pd.read_csv(PROC / "ucdp_theatre_days.csv").pivot(index="day", columns="theatre", values="events")
    c = w.cumsum()
    after = c.shift(-AFTER) - c
    before = (c - c.shift(BEFORE)) * AFTER / BEFORE
    return np.log((after + 1) / (before + 1)).loc["2022-01-01":].dropna()


def slope(d: pd.DataFrame, y: str, xs: list[str]) -> np.ndarray:
    """Least squares with a constant per site; coefficients of xs."""
    z = np.column_stack([d[x].to_numpy(float) for x in xs] + [(d["site"] == s).to_numpy(float) for s in ("Manifold", "Polymarket")])
    return np.linalg.lstsq(z, d[y].to_numpy(), rcond=None)[0][:len(xs)]


def resample(d: pd.DataFrame, stat, rng: np.random.Generator) -> np.ndarray:
    rows = [g.to_numpy() for _, g in pd.Series(np.arange(len(d))).groupby(d["cluster"].to_numpy(), sort=True)]
    return np.array([stat(d.iloc[np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])]) for _ in range(N_BOOT)])


def line(label: str, d: pd.DataFrame, stat, rng: np.random.Generator) -> dict:
    b = resample(d, stat, rng)
    return {"test": label, "questions": len(d), "theatre_quarters": d["cluster"].nunique(), "estimate": stat(d), "ci_low": np.percentile(b, 2.5),
            "ci_high": np.percentile(b, 97.5), "p": min(1.0, 2 * (1 + min((b <= 0).sum(), (b >= 0).sum())) / (N_BOOT + 1))}


def rotation_p(d: pd.DataFrame, w: pd.DataFrame, rng: np.random.Generator) -> float:
    col, row = w.columns.get_indexer(d["theatre"]), w.index.get_indexer(d["day"])
    v, r = w.to_numpy(), d["resid"].to_numpy()
    site = (d["site"] == "Manifold").to_numpy()
    for s in (site, ~site):
        r = np.where(s, r - r[s].mean() if s.any() else r, r)

    def coef(x: np.ndarray) -> float:
        for s in (site, ~site):
            x = np.where(s, x - x[s].mean() if s.any() else x, x)
        return float(x @ r / (x @ x))
    seen = coef(v[row, col])
    draws = np.array([coef(v[(row + k) % len(v), col]) for k in rng.integers(AFTER, len(v) - AFTER, N_PERM)])
    return float((1 + (np.abs(draws) >= abs(seen) - 1e-12).sum()) / (N_PERM + 1))


def main() -> None:
    rng = np.random.default_rng(2026)
    d, w = load(), change_series()
    d["sign"] = np.where(d["direction"] == "calm", -1.0, 1.0)
    settled, d = d, d[d["fair"]].reset_index(drop=True)
    esc, calm = d[d["direction"] == "escalation"], d[d["direction"] == "calm"]
    trend = lambda x: slope(x, "resid", ["time"])[0]
    both = lambda x: trend(x[x["sign"] > 0]) - trend(x[x["sign"] < 0])
    quiet = d[d["theatre"].isin(["taiwan", "korea"])]
    rows = [line(f"0 uncorrected yearly trend, {k} questions", settled[settled["direction"] == k], trend, rng) for k in ("escalation", "calm")]
    rows += [line("1 yearly trend, escalation questions", esc, trend, rng), line("1 yearly trend, calm questions", calm, trend, rng),
            line("1 difference between the two trends", d, both, rng), line("1 yearly trend, all questions", d, trend, rng),
            line("1 yearly trend, Taiwan and Korea (no fighting in any year)", quiet, trend, rng)]
    for site in ("Manifold", "Polymarket"):
        rows += [line(f"1 yearly trend, {k} questions, {site}", x[x["site"] == site], lambda g: np.polyfit(g["time"], g["resid"], 1)[0], rng)
                 for k, x in (("escalation", esc), ("calm", calm))]

    m = d[d["theatre"].isin(w.columns) & d["day"].isin(w.index)].copy()
    m["change"] = w.to_numpy()[w.index.get_indexer(m["day"]), w.columns.get_indexer(m["theatre"])]
    m["signed"] = m["change"] * m["sign"]
    for k, x in (("escalation", m[m["sign"] > 0]), ("calm", m[m["sign"] < 0])):
        r = line(f"2 effect of a change in real events, {k} questions", x, lambda g: slope(g, "resid", ["change"])[0], rng)
        rows.append(r | {"p": rotation_p(x, w, rng)})
    rows += [line("3 yearly trend, questions with event counts", m, trend, rng),
             line("3 the same, holding the change in events fixed", m, lambda g: slope(g, "resid", ["time", "signed"])[0], rng)]
    end = pd.to_datetime(settled["deadline"], errors="coerce")
    left = (end - pd.to_datetime(settled["day"])).dt.days
    p = settled[(settled["site"] == "Polymarket") & (end < "2026-12-14") & (left >= 0)].copy()
    p["log_left"] = np.log(left[p.index] + 1)
    rows += [line(f"4 yearly trend, {k} questions, Polymarket by scheduled end", p[p["direction"] == k], lambda g: slope(g, "resid", ["time", "log_left"])[0], rng)
             for k in ("escalation", "calm")]
    t = pd.DataFrame(rows)
    t.to_csv(ART / "learning_tests.csv", index=False)

    g = d.merge(m[["contract_id", "change"]], on="contract_id", how="left")
    y = g.groupby(["direction", "site", "year"]).agg(questions=("y", "size"), theatre_quarters=("cluster", "nunique"), mean_price=("p", "mean"), came_true=("y", "mean"),
                                                     came_true_minus_price=("resid", "mean"), mean_log_change_in_events=("change", "mean")).reset_index()
    y.to_csv(ART / "learning_by_year.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for k, color, x in (("escalation", "#bc4749", esc), ("calm", "#2a6f97", calm)):
        pts = []
        for yr, z in x.groupby("year"):
            if len(z) >= 10:
                b = resample(z, lambda q: q["resid"].mean(), rng)
                pts.append((yr, z["resid"].mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)))
        p = np.array(pts)
        off = -0.05 if k == "escalation" else 0.05
        ax.errorbar(p[:, 0] + off, p[:, 1], yerr=[p[:, 1] - p[:, 2], p[:, 3] - p[:, 1]], fmt="o-", color=color, capsize=3, label=f"{k} questions")
    ax.axhline(0, color="#9a9a9a", lw=1)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xticks(range(2022, 2027))
    ax.set_ylabel("share that came true minus price")
    ax.set_title("Conflict questions, both sites: error by direction (95% interval over theatre-quarters)", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(ART / "fig_learning_or_violence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    pd.set_option("display.width", 230)
    print(y.round(3).to_string(index=False), "\n")
    print(t.round(3).to_string(index=False))
    print("""
Caveats
- Coverage: five years, and a handful of wars; many of the 2026 questions concern one of them (Iran). UCDP counts only events with a death,
  and its 2026 figures are provisional and stop at 31 October, so test 2 leaves out questions read after 1 October 2026.
- Coding: theatre and direction come from wording rules; questions with no clear direction are left out. Windows of 90 and 30 days are a choice.
- Unobservable: what traders knew. Test 2 is partly true by construction (a strike that kills is both an answer and an event), so it shows
  how far surprise explains the errors, not what caused the violence. Sites also changed who trades and what is asked between years.""")


if __name__ == "__main__":
    main()
