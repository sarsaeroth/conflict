"""P2 step 16: rebuilding after a war, and how long it takes to rearm.

Step 8 measured GDP against its pre-war path. This step asks a plainer question of the
military and the economy alike: was a state below its pre-war level when the war ended,
and if so, how many years until it was back?

For every state in a finished war, each measure in the first full year of peace is set
against the last year before the war. A state is 'depleted' on a measure if it is below
90% of that level. For depleted states, the years until the measure is back at the
pre-war level are counted, up to ten; states not back by then, or whose data stop, are
censored and handled as such (Kaplan-Meier shares, log-rank test).

Being below the pre-war level also happens in peacetime, so the depletion shares are set
beside the same comparison over peacetime windows of the same span (the median war plus
one year: two years).

Measures: military spending in constant prices (bridged across the 1913/14 change of
currency as in step 14), armed forces, iron and steel, energy use, GDP (observed years).

Reads data/processed/nmc.csv, gdp.csv, wars.csv; data/raw/prices/.
Writes artifacts/rebuilding_depletion.csv, rebuilding_time.csv, rebuilding_by_length.csv,
fig_rebuilding_military.png, fig_rebuilding_gdp.png.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
PROC, ART = HERE.parent / "data" / "processed", HERE.parent / "artifacts"
spec = importlib.util.spec_from_file_location("wartime", HERE / "14_wartime_economy.py")
wartime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wartime)
INDICATORS = {"milex_real": "military spending, constant prices", "milper": "military personnel",
              "irst": "iron and steel", "pec": "energy consumption", "gdp": "GDP"}
DEPLETED, HORIZON = 0.9, 10
BLUE, RED, GREY = "#2a6f97", "#bc4749", "#9a9a9a"


def build(lv: pd.DataFrame) -> pd.DataFrame:
    wars = pd.read_csv(PROC / "wars.csv")
    fin = wars[~wars["ongoing"]]
    at_war = set()
    for r in wars.itertuples():
        at_war.update((r.ccode, y) for y in range(r.start_year, r.end_year + 1))
    rows = []
    for r in fin.itertuples():
        base, end = r.start_year - 1, r.end_year
        for ind, name in INDICATORS.items():
            first = wartime.index(lv, r.ccode, base, end + 1, ind)
            if np.isnan(first):
                continue
            years, event = np.nan, np.nan
            if first < DEPLETED:
                years, event = HORIZON, 0
                for k in range(1, HORIZON + 1):
                    if (r.ccode, end + k) in at_war and k > 1:   # next war begins: stop the clock
                        years, event = k - 1, 0
                        break
                    v = wartime.index(lv, r.ccode, base, end + k, ind)
                    if np.isnan(v):
                        years, event = k - 1, 0
                        break
                    if v >= 1:
                        years, event = k, 1
                        break
            rows.append({"war_num": r.war_num, "ccode": r.ccode, "state": r.state, "outcome": r.outcome,
                         "start_year": r.start_year, "end_year": end, "years_fought": end - r.start_year + 1,
                         "indicator": name, "first_peace_year_index": first, "depleted": first < DEPLETED,
                         "years_to_regain": years, "regained": event})
    return pd.DataFrame(rows)


def placebo(lv: pd.DataFrame) -> dict:
    """Share of peacetime two-year spans that end below 90% of where they began."""
    wars = pd.read_csv(PROC / "wars.csv")
    near = set()
    for r in wars.itertuples():
        near.update((r.ccode, y) for y in range(r.start_year - 2, r.end_year + 3))
    out = {}
    for ind, name in INDICATORS.items():
        col = lv[ind].where(lv[ind] > 0)
        prev = col.groupby(level=0).shift(2)
        gap = lv.index.get_level_values(1).to_series(index=lv.index).groupby(level=0).diff(2)
        ratio = (col / prev)[(gap == 2)]
        if ind == "milex_real":
            yr = ratio.index.get_level_values(1)
            ratio = ratio[~((yr >= wartime.SWITCH) & (yr - 2 < wartime.SWITCH))]
        ratio = ratio[[i not in near for i in ratio.index]].dropna()
        by_state = (ratio < DEPLETED).groupby(level=0).mean()
        out[name] = (by_state.mean(), len(by_state))
    return out


def depletion(d: pd.DataFrame, pl: dict) -> pd.DataFrame:
    rows = []
    for name in INDICATORS.values():
        x = d[d["indicator"] == name]
        w, l = x[x["outcome"] == "win"]["depleted"], x[x["outcome"] == "lose"]["depleted"]
        p = stats.fisher_exact([[w.sum(), len(w) - w.sum()], [l.sum(), len(l) - l.sum()]])[1]
        for label, g in (("winners", x[x["outcome"] == "win"]), ("losers", x[x["outcome"] == "lose"]),
                         ("no decision", x[x["outcome"] == "other"]), ("all", x)):
            k, n = int(g["depleted"].sum()), len(g)
            rows.append({"indicator": name, "group": label, "n_states": n, "below_90pct_of_prewar": k, "share": k / n if n else np.nan,
                         "median_index_first_peace_year": g["first_peace_year_index"].median(),
                         "p_all_vs_peacetime": stats.binomtest(k, n, pl[name][0]).pvalue if label == "all" else np.nan,
                         "p_winners_vs_losers": p if label in ("winners", "losers") else np.nan})
        rows.append({"indicator": name, "group": "peacetime two-year spans, per state", "n_states": pl[name][1], "share": pl[name][0]})
    return pd.DataFrame(rows)


def km(years: pd.Series, event: pd.Series, at: int) -> float:
    """Kaplan-Meier share back at the pre-war level within `at` years."""
    s = 1.0
    for t in sorted(set(years[event == 1])):
        if t > at:
            break
        s *= 1 - ((years == t) & (event == 1)).sum() / (years >= t).sum()
    return 1 - s


def km_median(years: pd.Series, event: pd.Series) -> float:
    for t in range(1, HORIZON + 1):
        if km(years, event, t) >= 0.5:
            return t
    return np.nan


def time_table(d: pd.DataFrame, split: str | None = None) -> pd.DataFrame:
    rows = []
    dep = d[d["depleted"]]
    for name in INDICATORS.values():
        x = dep[dep["indicator"] == name]
        if split is None:
            groups = [("winners", x[x["outcome"] == "win"]), ("losers", x[x["outcome"] == "lose"]), ("all", x)]
        else:
            groups = [("fought one or two calendar years", x[x["years_fought"] <= 2]), ("fought three or more", x[x["years_fought"] >= 3])]
        a, b = groups[0][1], groups[1][1]
        p = np.nan
        if len(a) > 3 and len(b) > 3:
            p = stats.logrank(stats.CensoredData.right_censored(a["years_to_regain"], a["regained"] == 0),
                              stats.CensoredData.right_censored(b["years_to_regain"], b["regained"] == 0)).pvalue
        for label, g in groups:
            if not len(g):
                continue
            y, e = g["years_to_regain"], g["regained"]
            rows.append({"indicator": name, "group": label, "n_depleted": len(g), "regained_within_10": int(e.sum()),
                         "back_within_2_years": km(y, e, 2), "back_within_5_years": km(y, e, 5), "back_within_10_years": km(y, e, 10),
                         "median_years": km_median(y, e),
                         "p_first_two_groups": p if label != "all" else np.nan})
    return pd.DataFrame(rows)


def figure(d: pd.DataFrame, name: str, title: str, fname: str) -> None:
    x = d[d["depleted"] & (d["indicator"] == name)]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for outcome, color, label in (("win", BLUE, "winners"), ("lose", RED, "losers")):
        g = x[x["outcome"] == outcome]
        if len(g) < 4:
            continue
        ax.step(range(0, HORIZON + 1), [0] + [km(g["years_to_regain"], g["regained"], t) for t in range(1, HORIZON + 1)],
                where="post", color=color, marker="o", ms=3, label=f"{label} (n={len(g)})")
    ax.set_ylim(0, 1)
    ax.set_xticks(range(0, HORIZON + 1))
    ax.set_xlabel("years after the war ended")
    ax.set_ylabel("share back at the pre-war level")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(ART / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    lv = wartime.levels()
    d = build(lv)
    tabs = {"rebuilding_depletion": depletion(d, placebo(lv)), "rebuilding_time": time_table(d),
            "rebuilding_by_length": time_table(d, "length")}
    for name, tab in tabs.items():
        tab.to_csv(ART / f"{name}.csv", index=False)
        print(f"\n{name}\n", tab.round(3).to_string(index=False))
    figure(d, "military spending, constant prices", "Military spending: states that ended the war below 90% of pre-war", "fig_rebuilding_military.png")
    figure(d, "GDP", "GDP: states that ended the war below 90% of pre-war", "fig_rebuilding_gdp.png")
    print("""
Caveats
- Coverage: annual GDP is mostly post-1950; states that ceased to exist or were absorbed
  have no first year of peace and are missing, which removes the most thoroughly defeated.
- Coding: 'back at the pre-war level' is a level, not a path; an economy that would have
  grown is still behind when it regains it. A state can be below its pre-war military level
  by choice or by treaty (demobilisation, imposed limits), not only by destruction.
- Unobservable: spending and headcount are not capability. Equipment lost and the time to
  replace it are not in these series.""")


if __name__ == "__main__":
    main()
