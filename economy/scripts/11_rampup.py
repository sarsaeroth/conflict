"""P2 step 11: how detectable is a pre-war ramp-up?

Question: in the years before a war starts, do the states that will fight it raise their
military spending, armed forces or heavy industry by more than states at peace do, and
would a rise have told an observer that war was coming?

Unit: a state-year t. Growth is measured up to the year before, so the war itself is not
in it: X[t-1] / X[t-4] (three years) and X[t-1] / X[t-2] (one year).
- Pre-war: t is the year a war starts, for states that fought from its first year, split
  into initiators (COW's coding) and the states on the other side. States already in
  another war in t-4..t-1 are dropped. Wars still being fought are included: the
  question needs a start date, not an outcome.
- Peacetime: the state fought no interstate war from t-4 to t+2.
Military spending is in constant prices (UK retail prices to 1913, US consumer prices
after) and is not measured across the 1913/14 change from pounds to dollars. Energy use
(coal-ton equivalents) and iron and steel (tons) are physical and have no such break.

Detectability is the chance that a pre-war state shows more growth than a state at peace
in the same decade (0.5 = no better than a coin). Intervals resample whole wars.

Reads data/processed/nmc.csv, wars.csv; data/raw/prices/.
Writes artifacts/rampup_growth.csv, rampup_alarm.csv, rampup_within_war.csv, fig_rampup.png.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parents[1]
PROC, ART, RAW = BASE / "data" / "processed", BASE / "artifacts", BASE / "data" / "raw"
SWITCH = 1914
N_BOOT = 2000
INDICATORS = {"milex_real": "military spending, constant prices", "milper": "military personnel",
              "pec": "energy consumption", "irst": "iron and steel"}
HORIZONS = {3: "three years", 1: "one year"}
BLUE, RED, GREY = "#2a6f97", "#bc4749", "#9a9a9a"


def state_years() -> pd.DataFrame:
    """One row per state-year with growth up to the year before and its group."""
    nmc, wars = pd.read_csv(PROC / "nmc.csv"), pd.read_csv(PROC / "wars.csv")
    uk = pd.read_csv(RAW / "prices" / "uk_rpi_long_run.csv", comment="#").set_index("year")["index"]
    us = pd.read_csv(RAW / "prices" / "us_cpi_long_run.csv", comment="#").set_index("year")["index"]
    nmc["milex_real"] = nmc["milex"] / np.where(nmc["year"] < SWITCH, nmc["year"].map(uk), nmc["year"].map(us))
    lv = nmc.set_index(["ccode", "year"])[list(INDICATORS)]
    lv = np.log(lv.where(lv > 0))

    at_war = set()
    for r in wars.itertuples():
        at_war.update((r.ccode, y) for y in range(r.start_year, r.end_year + 1))
    first = wars.groupby("war_num")["start_year"].transform("min")
    init_side = wars[wars["initiator"]].groupby("war_num")["side"].first()
    onset = {}
    for r in wars[wars["start_year"] == first].sort_values(["war_num", "ccode"]).itertuples():
        role = "initiator" if r.initiator else "target" if r.side != init_side.get(r.war_num) else None
        if role and (r.ccode, r.start_year) not in onset:
            onset[(r.ccode, r.start_year)] = (role, r.war_num)

    rows = []
    for (c, t) in lv.index:
        clean_before = not any((c, y) in at_war for y in range(t - 4, t))
        if (c, t) in onset and clean_before:
            group, war = onset[(c, t)]
        elif clean_before and not any((c, y) in at_war for y in range(t, t + 3)):
            group, war = "peacetime", -1
        else:
            continue
        row = {"ccode": c, "year": t, "group": group, "war_num": war, "decade": t // 10 * 10}
        for ind in INDICATORS:
            for h in HORIZONS:
                a, b = (c, t - 1 - h), (c, t - 1)
                ok = a in lv.index and b in lv.index
                if ok and ind == "milex_real" and (t - 1 - h < SWITCH) != (t - 1 < SWITCH):
                    ok = False
                row[f"{ind}_{h}"] = lv.at[b, ind] - lv.at[a, ind] if ok else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def detect(d: pd.DataFrame, col: str, group: str, rng: np.random.Generator) -> dict:
    """Chance a pre-war state shows more growth than a same-decade peacetime state."""
    pos = d[(d["group"] == group)].dropna(subset=[col])
    neg = {k: np.sort(g[col].dropna().to_numpy()) for k, g in d[d["group"] == "peacetime"].groupby("decade")}
    score, war = [], []
    for r in pos.itertuples():
        n = neg.get(r.decade, np.array([]))
        if len(n) < 10:
            continue
        x = getattr(r, col)
        score.append((np.searchsorted(n, x, "left") + np.searchsorted(n, x, "right")) / 2 / len(n))
        war.append(r.war_num)
    s = pd.Series(score, index=war)
    by_war = s.groupby(level=0).mean()
    ids = by_war.index.to_numpy()
    groups = {w: s.loc[[w]].to_numpy() for w in ids}
    boot = [np.concatenate([groups[w] for w in rng.choice(ids, len(ids))]).mean() for _ in range(N_BOOT)]
    return {"n_states": len(s), "n_wars": len(ids), "detectability": s.mean(),
            "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975),
            "p": stats.wilcoxon(by_war - 0.5).pvalue}


def growth_table(d: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for ind, name in INDICATORS.items():
        for h, hname in HORIZONS.items():
            col = f"{ind}_{h}"
            for group in ("initiator", "target", "peacetime"):
                x = d[d["group"] == group][col].dropna()
                row = {"indicator": name, "over": hname, "group": group, "n_states": len(x),
                       "median_growth_ratio": np.exp(x.median()), "share_up_25pct": (x >= np.log(1.25)).mean(),
                       "share_falling": (x < 0).mean()}
                if group != "peacetime":
                    row.update(detect(d, col, group, rng))
                rows.append(row)
    return pd.DataFrame(rows)


def alarm_table(d: pd.DataFrame) -> pd.DataFrame:
    """If a rise of this size over three years were treated as a warning."""
    rows = []
    for ind in ("milex_real", "milper"):
        x = d.dropna(subset=[f"{ind}_3"])
        pre, peace = x[x["group"] != "peacetime"], x[x["group"] == "peacetime"]
        for thr in (1.25, 1.5, 2.0):
            hit = lambda g: (g[f"{ind}_3"] >= np.log(thr))
            flagged = hit(pre).sum() + hit(peace).sum()
            rows.append({"indicator": INDICATORS[ind], "rise_over_three_years": f"{thr:g}x or more",
                         "initiators_flagged": hit(pre[pre["group"] == "initiator"]).mean(),
                         "targets_flagged": hit(pre[pre["group"] == "target"]).mean(),
                         "peacetime_years_flagged": hit(peace).mean(),
                         "flagged_state_years": int(flagged),
                         "share_of_flags_followed_by_war": hit(pre).sum() / flagged,
                         "share_of_all_state_years_followed_by_war": len(pre) / len(x)})
    return pd.DataFrame(rows)


def within_war(d: pd.DataFrame) -> pd.DataFrame:
    """Did the initiator's side build up faster than the side it attacked?"""
    rows = []
    for ind, name in INDICATORS.items():
        col = f"{ind}_3"
        m = d[d["group"] != "peacetime"].dropna(subset=[col]).groupby(["war_num", "group"])[col].median().unstack().dropna()
        diff = m["initiator"] - m["target"]
        rows.append({"indicator": name, "n_wars": len(diff), "initiator_grew_faster": int((diff > 0).sum()),
                     "share": (diff > 0).mean(), "median_initiator_growth_ratio": np.exp(m["initiator"].median()),
                     "median_target_growth_ratio": np.exp(m["target"].median()),
                     "p": stats.wilcoxon(diff).pvalue})
    return pd.DataFrame(rows)


def figure(d: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for group, color, style in (("initiator", RED, "-"), ("target", BLUE, "-"), ("peacetime", GREY, "--")):
        x = np.sort(d[d["group"] == group]["milex_real_3"].dropna().to_numpy())
        label = {"initiator": "states about to start a war", "target": "states about to be attacked",
                 "peacetime": "states at peace"}[group]
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=color, ls=style, label=f"{label} (n={len(x)})")
    ticks = [0.5, 0.75, 1, 1.5, 2, 3, 4]
    ax.set_xlim(np.log(0.4), np.log(5))
    ax.set_xticks(np.log(ticks))
    ax.set_xticklabels([f"{t:g}x" for t in ticks])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_ylim(0, 1)
    ax.set_xlabel("military spending in the year before, relative to three years earlier (constant prices)")
    ax.set_ylabel("share of states with no more growth than this")
    ax.set_title("Military spending before a war and in peacetime")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(ART / "fig_rampup.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rng = np.random.default_rng(2026)
    d = state_years()
    print(d["group"].value_counts().to_string())
    for name, tab in (("rampup_growth", growth_table(d, rng)), ("rampup_alarm", alarm_table(d)),
                      ("rampup_within_war", within_war(d))):
        tab.to_csv(ART / f"{name}.csv", index=False)
        print(f"\n{name}\n", tab.round(3).to_string(index=False))
    figure(d)
    print("""
Caveats
- Coverage: annual figures only, so a build-up in the months before a war that starts early
  in the year falls inside the war year and is not seen. Pre-1914 spending is thin.
- Coding: 'initiator' is COW's coding of who began the fighting. States already at war are
  left out, which removes the build-ups that follow from an earlier war.
- Unobservable: these are budgets and headcounts as later compiled, not what an opponent
  could see at the time; mobilization, deployments and reserves called up are not in them.
- Peacetime years are from the same decade, so a decade in which everyone arms (the 1930s)
  counts as no signal for any one state.""")


if __name__ == "__main__":
    main()
