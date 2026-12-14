"""P2 step 14: what happens to a war economy as the war goes on?

Step 8 compared GDP after a war with the path before it. This step looks inside the war:
year by year, how GDP, energy use, iron and steel output, armed forces and military
spending move relative to the last year of peace, for the states that went on to win and
to lose. Germany in the two world wars is the familiar case: early gains, then an economy
that fell behind its opponents' as the war lengthened.

Unit: a state in a war, from the year it entered. Year 1 is the calendar year it entered;
every index is relative to the year before. GDP uses observed years only (no values
filled between benchmarks). Military spending is in constant prices; a window that
crosses the 1913/14 change from pounds to dollars is converted at the gold parity of
4.8665 dollars to the pound and deflated by US prices.

1. Path by year of war, for everyone still fighting and for wars of at least four
   calendar years (so the same states are followed throughout).
2. Annual GDP growth in the first, second and later years of war against peacetime years.
3. Where each state stood when its war ended, by how long it fought.
4. The winner's side against the loser's by year of war: does the gap widen?
5. Tests of the winners' greater expansion in long wars: by state and by war, without
   the world wars, and at each state's own peak so that losers knocked out early count.
6. The great powers in the two world wars, for reference.

Reads data/processed/nmc.csv, gdp.csv, wars.csv; data/raw/prices/.
Writes artifacts/wartime_path.csv, wartime_growth.csv, wartime_by_length.csv,
wartime_gap.csv, wartime_mobilization_tests.csv, wartime_cases.csv, fig_wartime_gdp.png, fig_wartime_forces.png.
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
SWITCH, PARITY = 1914, 4.8665
MAX_YEAR = 6
INDICATORS = {"gdp": "GDP", "pec": "energy consumption", "irst": "iron and steel", "milper": "military personnel",
              "milex_real": "military spending, constant prices"}
WORLD_WARS = {106: "World War I", 139: "World War II"}
POWERS = {255: "Germany", 200: "United Kingdom", 220: "France", 365: "Russia / USSR", 2: "United States", 740: "Japan",
          325: "Italy", 300: "Austria-Hungary"}
BLUE, RED, GREY = "#2a6f97", "#bc4749", "#9a9a9a"


def levels() -> pd.DataFrame:
    nmc, gdp = pd.read_csv(PROC / "nmc.csv"), pd.read_csv(PROC / "gdp.csv")
    gdp = gdp[~gdp["gdp_interpolated"]][["ccode", "year", "gdp"]]
    d = nmc.merge(gdp, on=["ccode", "year"], how="left")
    uk = pd.read_csv(RAW / "prices" / "uk_rpi_long_run.csv", comment="#").set_index("year")["index"]
    us = pd.read_csv(RAW / "prices" / "us_cpi_long_run.csv", comment="#").set_index("year")["index"]
    d["milex_real"] = d["milex"] / np.where(d["year"] < SWITCH, d["year"].map(uk), d["year"].map(us))
    d["milex_bridge"] = d["milex"] * np.where(d["year"] < SWITCH, PARITY, 1.0) / d["year"].map(us)
    return d.set_index(["ccode", "year"])


def index(lv: pd.DataFrame, c: int, base: int, year: int, ind: str) -> float:
    if (c, base) not in lv.index or (c, year) not in lv.index:
        return np.nan
    col = "milex_bridge" if ind == "milex_real" and (base < SWITCH) != (year < SWITCH) else ind
    a, b = lv.at[(c, base), col], lv.at[(c, year), col]
    return b / a if a > 0 and b >= 0 else np.nan


def panel(lv: pd.DataFrame) -> pd.DataFrame:
    wars = pd.read_csv(PROC / "wars.csv")
    wars = wars[~wars["ongoing"]]
    rows = []
    for r in wars.itertuples():
        base, n_years = r.start_year - 1, r.end_year - r.start_year + 1
        for k in range(1, n_years + 1):
            row = {"war_num": r.war_num, "war_name": r.war_name, "ccode": r.ccode, "state": r.state, "side": r.side,
                   "outcome": r.outcome, "war_year": k, "years_fought": n_years, "year": base + k}
            for ind in INDICATORS:
                row[ind] = index(lv, r.ccode, base, base + k, ind)
            row["gdp_growth"] = np.log(index(lv, r.ccode, base + k - 1, base + k, "gdp"))
            rows.append(row)
    return pd.DataFrame(rows)


def path(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sample, x in (("all states still at war", p), ("wars of four calendar years or more", p[p["years_fought"] >= 4])):
        for outcome in ("win", "lose"):
            for k in range(1, MAX_YEAR + 1):
                g = x[(x["outcome"] == outcome) & (x["war_year"] == k)]
                row = {"states": sample, "outcome": outcome, "year_of_war": k}
                for ind, name in INDICATORS.items():
                    row[f"{name}: n"], row[f"{name}: median index"] = int(g[ind].notna().sum()), g[ind].median()
                rows.append(row)
    return pd.DataFrame(rows)


def growth(p: pd.DataFrame, lv: pd.DataFrame) -> pd.DataFrame:
    """Annual GDP growth by year of war, one value per state and war, against peacetime."""
    wars = pd.read_csv(PROC / "wars.csv")
    at_war = set()
    for r in wars.itertuples():
        at_war.update((r.ccode, y) for y in range(r.start_year - 1, r.end_year + 3))
    g = np.log(lv["gdp"]).groupby(level=0).diff()
    yr = lv.index.get_level_values(1).to_series(index=lv.index)
    g[yr.groupby(level=0).diff() != 1] = np.nan
    peace = g[[i not in at_war for i in g.index]].dropna()
    peace_state = peace.groupby(level=0).median()
    p = p.assign(stage=np.select([p["war_year"] == 1, p["war_year"] == 2], ["first year", "second year"], "third year on"))
    rows = [{"stage": "peacetime", "outcome": "all", "n_states": len(peace_state),
             "median_annual_gdp_growth": np.exp(peace_state.median()) - 1}]
    for stage in ("first year", "second year", "third year on"):
        vals = {}
        for outcome in ("win", "lose", "other"):
            x = p[(p["stage"] == stage) & (p["outcome"] == outcome)].groupby(["war_num", "ccode"])["gdp_growth"].mean().dropna()
            vals[outcome] = x
            rows.append({"stage": stage, "outcome": {"other": "no decision"}.get(outcome, outcome), "n_states": len(x),
                         "median_annual_gdp_growth": np.exp(x.median()) - 1, "share_shrinking": (x < 0).mean(),
                         "p_vs_peacetime": stats.mannwhitneyu(x, peace_state).pvalue if len(x) > 4 else np.nan})
        rows.append({"stage": stage, "outcome": "win against lose", "n_states": len(vals["win"]) + len(vals["lose"]),
                     "p_vs_peacetime": np.nan, "p_win_vs_lose": stats.mannwhitneyu(vals["win"], vals["lose"]).pvalue})
    return pd.DataFrame(rows)


def by_length(p: pd.DataFrame) -> pd.DataFrame:
    last = p[p["war_year"] == p["years_fought"]].copy()
    last["length"] = pd.cut(last["years_fought"], [0, 1, 2, 4, 99], labels=["one calendar year", "two", "three or four", "five or more"])
    rows = []
    for outcome in ("win", "lose"):
        x = last[last["outcome"] == outcome]
        for length, g in x.groupby("length", observed=True):
            row = {"outcome": outcome, "calendar_years_fought": length}
            for ind, name in INDICATORS.items():
                row[f"{name}: n"], row[f"{name}: median index at war's end"] = int(g[ind].notna().sum()), g[ind].median()
            rows.append(row)
        row = {"outcome": outcome, "calendar_years_fought": "rank correlation with years fought"}
        for ind, name in INDICATORS.items():
            v = x.dropna(subset=[ind])
            rho = stats.spearmanr(v["years_fought"], v[ind])
            row[f"{name}: n"], row[f"{name}: median index at war's end"], row[f"{name}: p"] = len(v), rho.statistic, rho.pvalue
        rows.append(row)
    return pd.DataFrame(rows)


def gap(p: pd.DataFrame) -> pd.DataFrame:
    """Within a war and year, the winners' median index over the losers'."""
    rows = []
    for ind, name in INDICATORS.items():
        m = p[p["outcome"].isin(["win", "lose"])].groupby(["war_num", "war_year", "outcome"])[ind].median().unstack().dropna()
        r = np.log(m["win"] / m["lose"].where(m["lose"] > 0)).replace([np.inf, -np.inf], np.nan).dropna()
        for k in range(1, 5):
            x = r[r.index.get_level_values("war_year") == k]
            if len(x) < 5:
                continue
            rows.append({"indicator": name, "year_of_war": k, "n_wars": len(x), "median_winner_over_loser": np.exp(x.median()),
                         "winners_ahead": (x > 0).mean(), "p": stats.wilcoxon(x).pvalue})
    return pd.DataFrame(rows)


def mobilization_tests(p: pd.DataFrame) -> pd.DataFrame:
    """Is the winners' greater expansion in long wars more than chance, and does it
    survive dropping the world wars and counting losers who left the war early?"""
    wl = p[p["outcome"].isin(["win", "lose"])]
    war_years = wl.groupby("war_num")["year"].agg(lambda y: y.max() - y.min() + 1)
    long_wars = set(war_years[war_years >= 4].index)
    rows = []

    def compare(x: pd.DataFrame, col: str, measure: str, sample: str) -> None:
        w, l = x[x["outcome"] == "win"][col].dropna(), x[x["outcome"] == "lose"][col].dropna()
        by_war = x.dropna(subset=[col]).groupby(["war_num", "outcome"])[col].median().unstack().dropna()
        k = int((by_war["win"] > by_war["lose"]).sum()) if len(by_war) else 0
        rows.append({"measure": measure, "sample": sample, "n_winners": len(w), "n_losers": len(l),
                     "median_winners": w.median(), "median_losers": l.median(),
                     "p_states": stats.mannwhitneyu(w, l).pvalue if len(w) > 2 and len(l) > 2 else np.nan,
                     "n_wars": len(by_war), "wars_where_winners_expanded_more": k,
                     "p_wars": stats.binomtest(k, len(by_war), 0.5).pvalue if len(by_war) else np.nan})

    for ind in ("milper", "milex_real", "gdp"):
        name = INDICATORS[ind]
        y4 = wl[(wl["years_fought"] >= 4) & (wl["war_year"] == 4)]
        compare(y4, ind, f"{name}: index in fourth year", "states that fought four calendar years or more")
        compare(y4[~y4["war_num"].isin(WORLD_WARS)], ind, f"{name}: index in fourth year", "the same, without the world wars")
        # every state in a long war, at its own peak, so losers knocked out early are counted
        peak = wl[wl["war_num"].isin(long_wars)].groupby(["war_num", "ccode", "outcome"])[ind].max().reset_index()
        compare(peak, ind, f"{name}: highest index while at war", "every state in a war of four years or more")
        compare(peak[~peak["war_num"].isin(WORLD_WARS)], ind, f"{name}: highest index while at war", "the same, without the world wars")
        y2 = wl[(wl["years_fought"] >= 2) & (wl["war_year"] == 2)]
        compare(y2, ind, f"{name}: index in second year", "states that fought two calendar years or more")
    exits = wl[wl["war_num"].isin(long_wars)].groupby(["war_num", "ccode", "outcome"])["years_fought"].first().reset_index()
    for outcome, label in (("win", "winners"), ("lose", "losers")):
        x = exits[exits["outcome"] == outcome]
        rows.append({"measure": "share of states in wars of four years or more that fought fewer than four",
                     "sample": f"eventual {label}", f"n_{label}": len(x), f"median_{label}": (x["years_fought"] < 4).mean()})
    return pd.DataFrame(rows)


def cases(p: pd.DataFrame) -> pd.DataFrame:
    x = p[p["war_num"].isin(WORLD_WARS) & p["ccode"].isin(POWERS)].copy()
    x["war"], x["power"] = x["war_num"].map(WORLD_WARS), x["ccode"].map(POWERS)
    out = x[["war", "power", "outcome", "year", "war_year", *INDICATORS]].rename(columns=INDICATORS)
    return out.sort_values(["war", "power", "year"])


def figure(pt: pd.DataFrame, name: str, top: float, ylabel: str, fname: str) -> None:
    x = pt[pt["states"] == "wars of four calendar years or more"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for outcome, color, label in (("win", BLUE, "states that won"), ("lose", RED, "states that lost")):
        g = x[(x["outcome"] == outcome) & (x[f"{name}: n"] >= 5)]
        ax.plot([0, *g["year_of_war"]], [1, *g[f"{name}: median index"]], marker="o", color=color,
                label=f"{label} (n={int(g[f'{name}: n'].iloc[0])} in year 1)")
    ax.axhline(1, color="k", lw=0.8, ls="--")
    ax.set_ylim(0, top)
    ax.set_xticks(range(0, MAX_YEAR + 1))
    ax.set_xticklabels(["year before", *[str(k) for k in range(1, MAX_YEAR + 1)]])
    ax.set_xlabel("year of war")
    ax.set_ylabel(f"{ylabel} relative to the last year of peace (median)")
    ax.set_title(f"{ylabel} through wars of four years or more")
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(ART / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    lv = levels()
    p = panel(lv)
    tabs = {"wartime_path": path(p), "wartime_growth": growth(p, lv), "wartime_by_length": by_length(p),
            "wartime_gap": gap(p), "wartime_mobilization_tests": mobilization_tests(p),
            "wartime_cases": cases(p)}
    for name, tab in tabs.items():
        tab.to_csv(ART / f"{name}.csv", index=False)
        print(f"\n{name}\n", tab.round(3).to_string(index=False))
    figure(tabs["wartime_path"], "GDP", 1.6, "GDP", "fig_wartime_gdp.png")
    figure(tabs["wartime_path"], "military personnel", 10, "Armed forces", "fig_wartime_forces.png")
    print("""
Caveats
- Coverage: annual GDP during a war exists mostly for the world wars and after 1950, so the
  long-war paths are largely the great powers of 1914-18 and 1939-45, and Korea and Vietnam.
- Coding: calendar years, so 'year 1' may be a few weeks of war. States that were occupied
  or ceased to exist drop out, which flatters the losers' later years.
- Unobservable: output is not welfare. A war economy at full stretch records high GDP while
  consumption falls; destruction of capital shows only afterwards.
- Selection: which wars last is decided by the fighting, so later years describe the wars
  nobody could end, not what a longer war would do to any given state.""")


if __name__ == "__main__":
    main()
