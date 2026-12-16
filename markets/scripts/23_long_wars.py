"""Markets step 23: are questions about long-running wars the overpriced ones?

Step 20: Manifold overpriced Ukraine and Gaza every year and not Iran. Neither traders, violence nor news coverage accounts for it (steps 18, 20,
22). The idea here: in a long war a question asks whether something will change soon, and mostly it does not.

A war is running on a day if its theatre had 83 or more UCDP deaths in some 30-day stretch ending in the 60 days before (83 in 30 days is the pace of
UCDP's 1,000 a year). Its age runs from the first such day, bridging gaps of up to 60 days. Only days before the reading are used. Long = 180 days or more.
Error = outcome minus price a week after opening, turned so that it always refers to the side that means a change: CONTINUITY lists the
questions where 'yes' means things stay as they are (picked from the wording, without seeing outcomes), and these are flipped.
Negative = change was overpriced.

Tests, fixed before errors were set against war age. The averages by theatre were already known, so test 1 mostly restates step 20; test 2 is the new one.
1. Long wars against everything else.
2. The same war early against late (a constant per theatre), and the slope on the log of its age.
3. Price and share that came true, separately, long against the rest.
4. Continuity questions, which the idea says should be underpriced.
5. How much of Manifold's gap between Iran and Ukraine and Gaza the estimate from inside wars predicts.

Intervals and p-values resample theatre-quarters (2,000 draws). That treats quarters of one war as separate, so for test 1, which rests on two wars, they are too
narrow; leaving out one theatre at a time shows how much rests on each.

Reads steps 15, 18, 20 and data/processed/ucdp_theatre_days.csv. Writes artifacts/long_war_tests.csv, long_war_by_age.csv, fig_long_wars.png.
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
PACE, LOW_PACE, BRIDGE, LONG = 83, 25, 60, 180
CONTINUITY = ("2QgRCnRsPn 2c5uqSUngL 6ghnZA5Enh 89iK6eAlxUQl Os5tRR9qpy RLu809dPcp ZtlQcLdy9u ndhwcs9gag pcLlvTp0ELpy qlQzl2llzE uEIhnZcnUL v2wzinjxdg x5mG8W082Ja3 "
              "1167607 1178057 1273938 1359830 1385900 1551490 1706421 1918791 2002497 2036399 2308197 500806 509713 510221 668679 701397").split()
AGES = [("no war\nrunning", -1, 0), ("under 3\nmonths", 0, 91), ("3 to 6", 91, 183), ("6 to 12", 183, 365), ("1 to 2\nyears", 365, 730), ("over 2\nyears", 730, 99999)]

spec = importlib.util.spec_from_file_location("traders", Path(__file__).with_name("20_same_traders.py"))
step20 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step20)


def war_age(pace: float) -> pd.DataFrame:
    """Day by theatre: days since the running war began, or -1. Row for day t uses deaths up to the day before."""
    u = pd.read_csv(PROC / "ucdp_theatre_days.csv").pivot(index="day", columns="theatre", values="deaths")
    hot = (u.shift(1).rolling(30, min_periods=1).sum() >= pace).to_numpy()
    out = np.full(hot.shape, -1)
    for j in range(hot.shape[1]):
        start = last = None
        for i in range(len(hot)):
            if hot[i, j]:
                if last is None or i - last > BRIDGE:
                    start = i
                last = i
            if last is not None and i - last <= BRIDGE:
                out[i, j] = i - start
    return pd.DataFrame(out, index=u.index, columns=u.columns)


def fit(d: pd.DataFrame, y: str, x: str, theatres: bool, year: bool, w: np.ndarray) -> float:
    z = [d[x].to_numpy(float)[:, None], pd.get_dummies(d["site"]).to_numpy(float)]
    if theatres:
        z.append(pd.get_dummies(d["theatre"]).to_numpy(float))
    if year:
        z.append(d["time"].to_numpy()[:, None] - 2024)
    s = np.sqrt(w)[:, None]
    z = np.column_stack(z) * s
    return float(np.linalg.lstsq(z, d[y].to_numpy(float) * s[:, 0], rcond=None)[0][0])


def line(label: str, d: pd.DataFrame, rng: np.random.Generator, y: str = "change_error", x: str = "long", theatres: bool = False, year: bool = False) -> dict:
    d = d.reset_index(drop=True)
    code, m = step20.draws(d["cluster"], rng)
    seen = fit(d, y, x, theatres, year, np.ones(len(d)))
    boot = np.array([fit(d, y, x, theatres, year, r[code].astype(float)) for r in m])
    return step20.summarise(label, seen, boot, len(d), "questions", code.max() + 1) | {"in_long_wars": int(d["long"].sum())}


def average(label: str, d: pd.DataFrame, col: str, rng: np.random.Generator) -> dict:
    code, m = step20.draws(d["cluster"], rng)
    num, den = np.bincount(code, d[col]), np.bincount(code)
    return step20.summarise(label, num.sum() / den.sum(), (m @ num) / (m @ den), len(d), "questions", len(num)) | {"in_long_wars": int(d["long"].sum())}


def main() -> None:
    rng = np.random.default_rng(2026)
    d = step20.both_sites()
    ages = {p: war_age(p) for p in (PACE, LOW_PACE)}
    d = d[d["theatre"].isin(ages[PACE].columns) & d["day"].isin(ages[PACE].index)].reset_index(drop=True)
    stays = d["contract_id"].isin(CONTINUITY)
    d["stays"] = stays
    d["change_price"], d["change_true"] = np.where(stays, 1 - d["p"], d["p"]), np.where(stays, 1 - d["y"], d["y"])
    d["change_error"] = d["change_true"] - d["change_price"]
    for p, a in ages.items():
        d[f"age{p}"] = a.to_numpy()[a.index.get_indexer(d["day"]), a.columns.get_indexer(d["theatre"])]
    d["age"] = d[f"age{PACE}"]
    d["long"], d["long_low"] = (d["age"] >= LONG).astype(float), (d[f"age{LOW_PACE}"] >= LONG).astype(float)
    d["log_age"] = np.log10(d["age"].clip(lower=0) + 30)
    print(d.groupby(["theatre", "site"]).agg(questions=("y", "size"), in_war=("age", lambda v: (v >= 0).sum()), in_long_war=("long", "sum"), by_low_pace=("long_low", "sum")).to_string(), "\n")
    samples = (("both sites", d), ("Manifold", d[d["site"] == "Manifold"]), ("Polymarket", d[d["site"] == "Polymarket"]))

    rows = []
    for name, x in samples:
        rows.append(line(f"1 {name}: long wars minus the rest", x, rng))
        rows.append(line(f"2 {name}: the same theatre, long minus before", x, rng, theatres=True))
        rows.append(line(f"2 {name}: the same war, ten times older", x[x["age"] >= 0], rng, x="log_age", theatres=True))
    rows.append(line("1 both sites, yearly trend held", d, rng, year=True))
    rows.append(line("2 both sites: the same theatre, yearly trend held", d, rng, theatres=True, year=True))
    rows.append(line("1 both sites, war from 25 deaths in 30 days", d, rng, x="long_low"))
    rows.append(line("2 both sites: the same theatre, war from 25 deaths in 30 days", d, rng, x="long_low", theatres=True))
    for name, x in samples:
        rows += [line(f"3 {name}: long minus the rest, {what}", x, rng, y=col) for what, col in (("price", "change_price"), ("share that came true", "change_true"))]
    for t in sorted(d.loc[d["long"] > 0, "theatre"].unique()) + ["iran"]:
        rows.append(line(f"1 both sites, without {t}", d[d["theatre"] != t], rng))
        rows.append(line(f"2 both sites: the same theatre, without {t}", d[d["theatre"] != t], rng, theatres=True))
    s = d[d["stays"]].reset_index(drop=True)
    rows.append(average("4 continuity questions: came true minus price", s, "resid", rng))

    code, m = step20.draws(d["cluster"], rng)
    mani = (d["site"] == "Manifold").to_numpy()
    iran, rest = mani & (d["theatre"] == "iran").to_numpy(), mani & d["theatre"].isin(["ukraine", "gaza"]).to_numpy()

    def gap(w: np.ndarray) -> tuple[float, float]:
        mean = lambda c, k: np.average(d[c].to_numpy()[k], weights=w[k])
        return mean("change_error", iran) - mean("change_error", rest), fit(d, "change_error", "long", True, False, w) * (mean("long", iran) - mean("long", rest))
    seen, boot = gap(np.ones(len(d))), np.array([gap(r[code].astype(float)) for r in m])
    rows += [step20.summarise(f"5 Manifold, Iran minus Ukraine and Gaza: {k}", seen[j], boot[:, j], int(iran.sum() + rest.sum()), "questions", code.max() + 1) for j, k in enumerate(("error", "error predicted from war age"))]
    t = pd.DataFrame(rows)
    t.to_csv(ART / "long_war_tests.csv", index=False)

    out = []
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for site, color, off in (("Manifold", "#bc4749", -0.06), ("Polymarket", "#2a6f97", 0.06)):
        for k, (label, lo, hi) in enumerate(AGES):
            q = d[(d["site"] == site) & (d["age"] >= lo) & (d["age"] < hi)].reset_index(drop=True)
            if len(q) < 10:
                continue
            r = average(label.replace("\n", " "), q, "change_error", rng)
            out.append({"site": site, "war_age": r["test"], "position": k, "questions": len(q), "theatres": q["theatre"].nunique(), "price": q["change_price"].mean(), "came_true": q["change_true"].mean(),
                        "error": r["estimate"], "ci_low": r["ci_low"], "ci_high": r["ci_high"]})
        v = pd.DataFrame([o for o in out if o["site"] == site])
        ax.errorbar(v["position"] + off, v["error"], yerr=[v["error"] - v["ci_low"], v["ci_high"] - v["error"]], fmt="o-", color=color, capsize=3, label=site)
    ax.axhline(0, color="#9a9a9a", lw=1)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xticks(range(len(AGES)), [a[0] for a in AGES])
    ax.set_xlabel("how long the war had been running")
    ax.set_ylabel("share that came true minus price")
    ax.set_title("Conflict questions: error by age of the war (95% interval over theatre-quarters)", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(ART / "fig_long_wars.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    out = pd.DataFrame(out)
    out.drop(columns="position").to_csv(ART / "long_war_by_age.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(t.round(4).to_string(index=False), "\n")
    print(out.round(3).to_string(index=False))
    print(d[d["theatre"].isin(["ukraine", "gaza", "lebanon", "iran", "yemen"])].groupby(["theatre", "site", "long"])["change_error"].agg(["size", "mean"]).round(3).to_string())
    print("""
Caveats
- Coverage: long wars here are almost only Ukraine and Gaza, so 'long' cannot be told apart from whatever else those two share.
- Coding: the pace, the bridge of 60 days and the 180-day line are choices. Inside one war, age and calendar time are nearly the same thing.
- Unobservable: how far each question was from what was already happening; only plain continuity questions are marked.""")


if __name__ == "__main__":
    main()
