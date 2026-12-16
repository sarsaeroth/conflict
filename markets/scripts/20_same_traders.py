"""Markets step 20: did the traders change, did they learn, or did the questions change?

Steps 16 and 18: conflict questions opened in 2022-2024 came true less often than priced, and that gap shrank
by 2026, for reasons other than more violence. Manifold's bets are public, so the traders can be followed.

Sample: step 18's Manifold questions under the same-window rule, and the bets of each question's first week (the
week that made the price those steps used). Error = outcome minus price, so negative means 'yes' was overpriced.
A trader's price on a question is the one left behind by their last bet that week. New or experienced is
judged at the first bet on the question: experienced = already traded on ten or more conflict questions here.
Most questions start at 50%, so the opening price is mainly a site default, not somebody's judgement.

Tests, fixed before the bets were seen (rows marked 'added' came later):
1. Where the week-one price comes from: the opener's starting price plus every move by new and by experienced
   traders. The parts add up exactly, so the yearly trend in the error splits into a trend for each part.
2. Inside the same question (a constant per question, so outcome and difficulty cancel): experienced against new on
   holding yes, price left behind, and return if held to the end.
3. The same traders over time: yearly trend in the error over trader-questions (each question counts once in all),
   with and without a constant per trader. The first mixes learning and turnover; the second is the same people.
4. Yearly trend over questions, holding fixed the trader mix, then the kind of question asked, then the opening price.
Added after a first look: the outcome and the price trend separately; how much of the trend each control removes, with its own
interval; gain per share (bounded, because return per mana has a long tail); whether one person does better against others on the same
question as they gain experience; other cut-offs for experience; and everything without bets placed by programs.
Theatre stood out among the three parts of 'kind of question' on Manifold, so the same split is run on Polymarket, which
did not suggest it: the yearly trend before and after a constant for each theatre (which war the question is about).

Intervals and p-values resample theatre-quarters (2,000 draws). Only totals over many traders are written.

Reads steps 15 and 18, data/raw/manifold/ (questions, bets, traders).
Writes artifacts/same_traders_tests.csv, same_traders_by_year.csv, error_by_theatre.csv,
fig_same_traders.png, fig_error_by_conflict.png.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw" / "manifold", ROOT / "data" / "processed", ROOT / "artifacts"
N_BOOT, DAY, EXPERIENCED = 2000, 86400, 10
MONTHS = "january february march april may june july august september october november december".split()
MONTH = r"(" + "|".join(f"{m}|{m[:3]}" for m in MONTHS) + r"|sept)\.?"


def named_date(q: str, opened: pd.Timestamp) -> pd.Timestamp | None:
    """The date a question names, by wording rules; without a year, the first such date after it opened."""
    s = q.lower()
    iso = re.search(r"\b(20[2-4]\d)-([01]\d)-([0-3]\d)\b", s)
    if iso:
        return pd.Timestamp(iso.group(0))
    year = re.search(r"\b(20[2-4]\d)\b", s)
    m = re.search(rf"\b{MONTH}\s+(\d{{1,2}})(st|nd|rd|th)?\b(?!\d)", s) or re.search(rf"\b(\d{{1,2}})(st|nd|rd|th)?\s+(?:of\s+)?{MONTH}\b", s)
    if m:
        month = next(g for g in m.groups() if g and g[:3].isalpha() and g not in ("st", "nd", "rd", "th"))
        day = int(next(g for g in m.groups() if g and g.isdigit()))
    else:
        m = re.search(rf"\b(before|by|in|of|until|during|through)\s+(?:the\s+)?(?:end\s+of\s+)?{MONTH}\b", s)
        if m:
            month = m.group(2)
            day = 1 if m.group(1) == "before" and "end of" not in s else 28
    if m:
        number = [x[:3] for x in MONTHS].index(month[:3]) + 1
        day = min(day, 28) if number == 2 else min(day, 30) if day <= 31 else 28
        y = int(year.group(1)) if year else opened.year
        d = pd.Timestamp(y, number, max(day, 1))
        return d + pd.DateOffset(years=1) if not year and d < opened.normalize() else d
    if year:
        y = int(year.group(1))
        return pd.Timestamp(y, 1, 1) if re.search(rf"\b(before|by)\s+{y}", s) else pd.Timestamp(y, 12, 31)
    if re.search(r"(end of|this) (the |this )?year|year[- ]end", s):
        return pd.Timestamp(opened.year, 12, 31)
    if re.search(r"(end of|this) (the |this )?month", s):
        return opened.normalize() + pd.offsets.MonthEnd(0)
    return None


def both_sites() -> pd.DataFrame:
    spec = importlib.util.spec_from_file_location("learning", Path(__file__).with_name("18_learning_or_violence.py"))
    step18 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step18)
    d = step18.load()
    return d[d["fair"]].reset_index(drop=True)


def questions(d: pd.DataFrame) -> pd.DataFrame:
    d = d[d["site"] == "Manifold"].reset_index(drop=True)
    c = pd.read_csv(PROC / "contracts_manifold.csv", dtype={"contract_id": str})
    d = d.merge(c[["contract_id", "kind", "opened"]], on="contract_id")
    left = [(named_date(q, pd.Timestamp(o)), pd.Timestamp(o)) for q, o in zip(d["question"], d["opened"])]
    days = pd.Series([(a - o).days if a is not None else np.nan for a, o in left], index=d.index)
    d["no_date"] = (days.isna() | (days < 0)).astype(float)
    d["log_days"] = np.log(days.where(days >= 0) + 1)
    d["log_days"] = d["log_days"].fillna(d["log_days"].mean())
    return d


def bets() -> pd.DataFrame:
    b = pd.read_csv(RAW / "bets.csv.gz", dtype={"contract_id": str}, low_memory=False)
    for k in ("isCancelled", "isRedemption", "isAnte"):
        b[k] = b[k].astype(str).str.lower().eq("true")
    b = b[b["probAfter"].notna()].copy()
    b["t"] = b["time_ms"] / 1000
    return b.sort_values(["contract_id", "t"], kind="stable")


def positions(b: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """One row per trader and question: first-week position, price left behind, and what they had done before."""
    real = b[(b["amount"] != 0) & ~b["isRedemption"] & ~b["isAnte"]]
    first = real.groupby(["trader", "contract_id"])["t"].min().reset_index(name="first").sort_values(["trader", "first"], kind="stable")
    first["before"] = first.groupby("trader").cumcount()
    w = real.merge(d[["contract_id", "y", "at"]], on="contract_id")
    w = w[w["t"] < w["at"]].copy()
    yes = w["outcome"].eq("YES").to_numpy()
    w["net"] = np.where(yes, w["shares"], -w["shares"])
    w["paid"] = np.where(w["amount"] > 0, w["amount"], 0.0)
    w["api"] = w["isApi"].astype(str).str.lower().eq("true").astype(float)
    w["gain"] = w["shares"] * np.where(yes, w["y"], 1 - w["y"]) - w["amount"]
    g = w.groupby(["contract_id", "trader"], sort=True)
    x = g.agg(net=("net", "sum"), paid=("paid", "sum"), gain=("gain", "sum"), left=("probAfter", "last"), api=("api", "mean")).reset_index()
    x = x.merge(first, on=["trader", "contract_id"])
    acc = pd.read_csv(RAW / "traders.csv.gz")
    x["age"] = (x["first"] - x["trader"].map(pd.to_datetime(acc.set_index("trader")["account_opened"]).map(lambda v: v.timestamp() if pd.notna(v) else np.nan))) / DAY
    x["exp"] = (x["before"] >= EXPERIENCED).astype(float)
    x["old"] = (x["age"] >= 365).astype(float)
    x["yes"] = (x["net"] > 0).astype(float).where(x["net"].abs() > 1e-6)
    x["back"] = (x["gain"] / x["paid"]).where(x["paid"] > 0)
    x["share_gain"] = (x["gain"] / x["net"].abs()).where(x["net"].abs() > 1).clip(-1, 1)
    x["log_before"] = np.log(x["before"] + 1)
    x = x.merge(d[["contract_id", "y", "time", "year", "cluster", "direction"]], on="contract_id")
    x["error"] = x["y"] - x["left"]
    x["weight"] = 1 / x.groupby("contract_id")["trader"].transform("size")
    return x


def draws(cluster: pd.Series, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    code = pd.factorize(cluster, sort=True)[0]
    k = code.max() + 1
    return code, rng.multinomial(k, np.full(k, 1 / k), N_BOOT)


def summarise(label: str, seen: float, boot: np.ndarray, n: int, unit: str, clusters: int) -> dict:
    return {"test": label, "n": n, "unit": unit, "theatre_quarters": clusters, "estimate": seen, "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
            "p": min(1.0, 2 * (1 + min((boot <= 0).sum(), (boot >= 0).sum())) / (N_BOOT + 1))}


def trend(y: np.ndarray, controls: np.ndarray, w: np.ndarray) -> float:
    s = np.sqrt(w)[:, None]
    return float(np.linalg.lstsq(controls * s, y * s[:, 0], rcond=None)[0][0])


def question_trend(d: pd.DataFrame, y: str, controls: list[np.ndarray], code: np.ndarray, m: np.ndarray) -> tuple[float, np.ndarray]:
    z = np.column_stack([d["time"] - 2024, np.ones(len(d))] + controls)
    v = d[y].to_numpy(float)
    return trend(v, z, np.ones(len(d))), np.array([trend(v, z, row[code].astype(float)) for row in m])


def within_question(x: pd.DataFrame, col: str, group: str, label: str, rng: np.random.Generator) -> dict:
    """Experienced minus new inside a question, every trader counting once."""
    z = x[x[col].notna() & x[group].notna()]
    z = z[z.groupby("contract_id")[group].transform("nunique") == 2]
    a = z[group] - z.groupby("contract_id")[group].transform("mean")
    b = z[col] - z.groupby("contract_id")[col].transform("mean")
    code, m = draws(z["cluster"], rng)
    num, den = np.bincount(code, a * b), np.bincount(code, a * a)
    return summarise(label, num.sum() / den.sum(), (m @ num) / (m @ den), len(z), f"trader-questions ({z['contract_id'].nunique()} questions)", len(num))


def own_progress(x: pd.DataFrame, col: str, label: str, rng: np.random.Generator) -> dict:
    """Effect of ten times more questions behind a trader, with a constant per question and per trader (constants not refitted in each draw)."""
    z = x[x[col].notna()]
    z = z[z.groupby("trader")["contract_id"].transform("size") >= 2].reset_index(drop=True)
    q, u = pd.factorize(z["contract_id"])[0], pd.factorize(z["trader"])[0]
    out = []
    for v in (z["log_before"].to_numpy() / np.log(10), z[col].to_numpy(float)):
        for _ in range(300):
            for g in (q, u):
                v = v - (np.bincount(g, v) / np.bincount(g))[g]
        out.append(v)
    code, m = draws(z["cluster"], rng)
    num, den = np.bincount(code, out[0] * out[1]), np.bincount(code, out[0] ** 2)
    return summarise(label, num.sum() / den.sum(), (m @ num) / (m @ den), len(z), f"trader-questions ({u.max() + 1} traders)", len(num))


def trader_trend(x: pd.DataFrame, same: bool, w: np.ndarray) -> float:
    t, e = x["time"].to_numpy() - 2024, x["error"].to_numpy()
    g = x["code"].to_numpy() if same else np.zeros(len(x), dtype=int)
    total = np.bincount(g, w)
    total[total == 0] = 1
    t = t - (np.bincount(g, w * t) / total)[g]
    e = e - (np.bincount(g, w * e) / total)[g]
    return float((w * t * e).sum() / (w * t * t).sum())


def main() -> None:
    rng = np.random.default_rng(2026)
    sites = both_sites()
    d, b = questions(sites), bets()
    x = positions(b, d)

    w = b.merge(d[["contract_id", "at"]], on="contract_id")
    w = w[w["t"] < w["at"]].copy()
    w["move"] = w["probAfter"] - w["probBefore"]
    w = w.merge(x[["contract_id", "trader", "exp"]], on=["contract_id", "trader"], how="left")
    g = w.groupby("contract_id")
    d["start"] = d["contract_id"].map(g["probBefore"].first())
    d["end"] = d["contract_id"].map(g["probAfter"].last())
    for name, v in (("new", 0.0), ("exp", 1.0)):
        d[f"push_{name}"] = d["contract_id"].map(w[w["exp"] == v].groupby("contract_id")["move"].sum()).fillna(0.0)
    d["rest"] = d["p"] - d["start"] - d["push_new"] - d["push_exp"]
    d["error"] = d["y"] - d["p"]
    d["start_error"] = d["y"] - d["start"]
    for k in ("push_new", "push_exp", "rest"):
        d[f"minus_{k}"] = -d[k]
    d["share_exp"] = d["contract_id"].map(x.groupby("contract_id")["exp"].mean())
    d["share_old"] = d["contract_id"].map(x.groupby("contract_id")["old"].mean())
    print(f"{len(d)} questions, {len(x)} trader-questions, {x['trader'].nunique()} traders; price rebuilt from the bets differs from step 09's by at most "
          f"{(d['end'] - d['p']).abs().max():.4f}; median |move not assigned| {d['rest'].abs().median():.4f}, largest {d['rest'].abs().max():.4f}")
    print(f"questions starting at exactly 50%: {(d['start'].sub(0.5).abs() < 1e-6).mean():.2f}")
    print(f"questions naming a date: {1 - d['no_date'].mean():.2f}\n")
    d = d[d["share_exp"].notna()].reset_index(drop=True)

    code, m = draws(d["cluster"], rng)
    k = code.max() + 1
    rows = []
    for label, y in (("1 yearly trend in error, questions", "error"), ("1 of which opener's starting price", "start_error"), ("1 of which moves by new traders", "minus_push_new"),
                     ("1 of which moves by experienced traders", "minus_push_exp"), ("1 of which moves not assigned", "minus_rest")):
        rows.append(summarise(label, *question_trend(d, y, [], code, m), len(d), "questions", k))
    for group, who in (("exp", "experienced minus new"), ("old", "accounts over a year old minus younger")):
        for col, what in (("yes", "share holding yes"), ("left", "price left behind"), ("back", "return per mana if held")):
            rows.append(within_question(x, col, group, f"2 same question, {who}: {what}", rng))

    rows.append(within_question(x, "share_gain", "exp", "added: same question, experienced minus new: gain per share", rng))
    for cut in (3, 25, 50):
        x["cut"] = (x["before"] >= cut).astype(float)
        rows += [within_question(x, col, "cut", f"added: same question, experienced means {cut}+ questions: {what}", rng) for col, what in (("yes", "share holding yes"), ("share_gain", "gain per share"))]
    rows += [own_progress(x, col, f"added: one person's progress, ten times more questions: {what}", rng) for col, what in (("yes", "share holding yes"), ("share_gain", "gain per share"))]

    x["code"] = pd.factorize(x["trader"])[0]
    c2, m2 = draws(x["cluster"], rng)
    base = x["weight"].to_numpy()
    plain, same = trader_trend(x, False, base), trader_trend(x, True, base)
    bp = np.array([[trader_trend(x, s, base * r[c2]) for s in (False, True)] for r in m2])
    for label, seen, boot in (("3 yearly trend in error, all trader-questions", plain, bp[:, 0]), ("3 the same traders over time", same, bp[:, 1]),
                              ("3 difference: traders coming and going", plain - same, bp[:, 0] - bp[:, 1])):
        rows.append(summarise(label, seen, boot, len(x), f"trader-questions ({x['trader'].nunique()} traders)", c2.max() + 1))

    mix = [d["share_exp"].to_numpy(), d["share_old"].to_numpy()]
    dummies = pd.get_dummies(d[["kind", "direction", "theatre"]], drop_first=True).to_numpy(float)
    asked = [dummies, d["log_days"].to_numpy(), d["no_date"].to_numpy()]
    plain, boot0 = question_trend(d, "error", [], code, m)
    days = [d["log_days"].to_numpy(), d["no_date"].to_numpy()]
    for label, z in (("4 holding the trader mix fixed", mix), ("4 holding the kind of question fixed", asked), ("4 holding the opening price fixed", [d["start"].to_numpy()]),
                     ("4 holding all three fixed", mix + asked + [d["start"].to_numpy()])):
        seen, boot = question_trend(d, "error", z, code, m)
        rows.append(summarise(label, seen, boot, len(d), "questions", k))
        rows.append(summarise(label.replace("4 holding", "added: trend removed by").replace(" fixed", ""), plain - seen, boot0 - boot, len(d), "questions", k))
    for label, z in (("time to the named date", days), ("theatre", [pd.get_dummies(d["theatre"], drop_first=True).to_numpy(float)]),
                     ("kind and direction", [pd.get_dummies(d[["kind", "direction"]], drop_first=True).to_numpy(float)])):
        seen, boot = question_trend(d, "error", z, code, m)
        rows.append(summarise(f"added: trend removed by {label} alone", plain - seen, boot0 - boot, len(d), "questions", k))
    for label, col in (("share that came true", "y"), ("price after a week", "p")):
        rows.append(summarise(f"added: yearly trend in {label}", *question_trend(d, col, [], code, m), len(d), "questions", k))
    human = x[x["api"] == 0].reset_index(drop=True)
    human["weight"] = 1 / human.groupby("contract_id")["trader"].transform("size")
    human["code"] = pd.factorize(human["trader"])[0]
    c3, m3 = draws(human["cluster"], rng)
    for same_one, label in ((False, "all trader-questions"), (True, "the same traders")):
        v = human["weight"].to_numpy()
        rows.append(summarise(f"added: without programs, yearly trend, {label}", trader_trend(human, same_one, v), np.array([trader_trend(human, same_one, v * r[c3]) for r in m3]),
                              len(human), f"trader-questions ({human['trader'].nunique()} traders)", c3.max() + 1))
    rows += [within_question(human, col, "exp", f"added: without programs, same question, experienced minus new: {what}", rng) for col, what in (("yes", "share holding yes"), ("share_gain", "gain per share"))]
    for site in ("Manifold", "Polymarket"):
        z = sites[sites["site"] == site].reset_index(drop=True)
        cz, mz = draws(z["cluster"], rng)
        s0, b0 = question_trend(z, "resid", [], cz, mz)
        s1, b1 = question_trend(z, "resid", [pd.get_dummies(z["theatre"], drop_first=True).to_numpy(float)], cz, mz)
        rows += [summarise(f"added: {site}, yearly trend {label}", seen, boot, len(z), "questions", cz.max() + 1)
                 for label, seen, boot in (("as it is", s0, b0), ("inside each theatre", s1, b1), ("removed by theatre", s0 - s1, b0 - b1))]
    sites.groupby(["site", "theatre", "year"]).agg(questions=("y", "size"), mean_price=("p", "mean"), came_true=("y", "mean"), error=("resid", "mean")).reset_index().to_csv(
        ART / "error_by_theatre.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    mani = sites[sites["site"] == "Manifold"]
    for names, color, off in ((["ukraine", "gaza"], "#bc4749", -0.05), (["iran"], "#2a6f97", 0.05)):
        v = []
        for yr, q in mani[mani["theatre"].isin(names)].groupby("year"):
            if len(q) >= 10:
                pick = q["resid"].to_numpy()[rng.integers(0, len(q), (N_BOOT, len(q)))].mean(1)
                v.append((yr, q["resid"].mean(), *np.percentile(pick, [2.5, 97.5])))
        v = np.array(v)
        ax.errorbar(v[:, 0] + off, v[:, 1], yerr=[v[:, 1] - v[:, 2], v[:, 3] - v[:, 1]], fmt="o-", color=color, capsize=3, label=" and ".join(n.title() for n in names))
    ax.axhline(0, color="#9a9a9a", lw=1)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xlim(2021.7, 2026.3)
    ax.set_xticks(range(2022, 2027))
    ax.set_ylabel("share that came true minus price")
    ax.set_title("Manifold: error by which conflict was asked about (years with 10+ questions, 95% interval)", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(ART / "fig_error_by_conflict.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    t = pd.DataFrame(rows)
    t.to_csv(ART / "same_traders_tests.csv", index=False)

    y = d.groupby("year").agg(questions=("y", "size"), came_true=("y", "mean"), starting_price=("start", "mean"), moved_by_new=("push_new", "mean"), moved_by_experienced=("push_exp", "mean"),
                              not_assigned=("rest", "mean"), price_after_a_week=("p", "mean"), error=("error", "mean"), share_experienced=("share_exp", "mean"),
                              share_accounts_over_a_year=("share_old", "mean"), days_to_named_date=("log_days", lambda v: np.exp(v.mean()) - 1)).reset_index()
    y["traders"] = y["year"].map(x.groupby("year")["trader"].nunique())
    y["share_of_bets_by_programs"] = y["year"].map(w.assign(year=w["contract_id"].map(d.set_index("contract_id")["year"])).groupby("year")["isApi"].apply(lambda v: v.astype(str).str.lower().eq("true").mean()))
    stay = x["trader"].map(x.groupby("trader")["year"].nunique()) >= 3
    groups = (("traders active in three or more years", x[stay], "#2a6f97", -0.05), ("all other traders", x[~stay], "#bc4749", 0.05))
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for label, z, color, off in groups:
        pts = []
        for yr, q in z.groupby("year"):
            q = q.assign(weight=1 / q.groupby("contract_id")["trader"].transform("size"))
            cc, mm = draws(q["cluster"], rng)
            num, den = np.bincount(cc, q["weight"] * q["error"]), np.bincount(cc, q["weight"])
            bb = (mm @ num) / (mm @ den)
            pts.append((yr, num.sum() / den.sum(), *np.percentile(bb, [2.5, 97.5]), q["trader"].nunique()))
        v = np.array(pts)
        ax.errorbar(v[:, 0] + off, v[:, 1], yerr=[v[:, 1] - v[:, 2], v[:, 3] - v[:, 1]], fmt="o-", color=color, capsize=3, label=label)
        y[f"error, {label}"], y[f"number, {label}"] = y["year"].map(dict(zip(v[:, 0], v[:, 1]))), y["year"].map(dict(zip(v[:, 0], v[:, 4])))
    ax.axhline(0, color="#9a9a9a", lw=1)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xticks(range(2022, 2027))
    ax.set_ylabel("outcome minus the price the trader left")
    ax.set_title("Manifold conflict questions: error by who was trading (95% interval over theatre-quarters)", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(ART / "fig_same_traders.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    y.to_csv(ART / "same_traders_by_year.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(y.round(3).to_string(index=False), "\n")
    print(t.round(4).to_string(index=False))
    print("""
Caveats
- Coverage: one play-money site, and few questions in 2022. Experience counts only these conflict questions, so nobody could be experienced early in 2022.
- Coding: dates in the wording are read by rule; a question's difficulty has no measure. Traders on one question share nearly the same price, so
  test 3 shows that turnover is not needed to produce the trend, not that individuals learned; test 2 and the 'one person' rows speak to that.
- Unobservable: people with several accounts, what a trader believed (a bet shows only which side of the price), and why questions were written.""")


if __name__ == "__main__":
    main()
