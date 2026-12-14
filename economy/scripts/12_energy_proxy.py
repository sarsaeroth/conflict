"""P2 step 12: can energy use stand in where money values are missing or not comparable?

NMC's primary energy consumption is in thousands of coal-ton equivalents (coal, and later
oil, gas and electricity converted to coal) and iron and steel output is in tons. Both are
physical units, the same in every year. GDP is missing or interpolated for many states
before 1950, and NMC military spending is in current pounds to 1913 and current dollars
after, at exchange rates.

1. Coverage: how many state-years each measure has, by era.
2. Agreement between states: within a year, do states rank the same on energy as on GDP
   and on military spending? And over time within a state: does three-year growth in
   energy track growth in GDP and in constant-price military spending?
3. Agreement between sides of a war: correlation of the log ratios, and how often the
   two measures name the same side as the stronger.
4. Outcomes: the core test (does the stronger side win; odds ratio per doubling) on GDP,
   on energy for the same wars, on energy for wars with no GDP, and on GDP with energy
   filled in where GDP is missing. Energy ratios run more extreme than GDP ratios, so the
   filled-in value is the energy log ratio times the slope that relates the two.

Reads data/processed/nmc.csv, gdp.csv, war_sides.csv; data/raw/prices/.
Writes artifacts/energy_coverage.csv, energy_agreement.csv, energy_wars.csv,
energy_outcomes.csv, fig_energy_vs_gdp.png.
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
PROC, ART, RAW = HERE.parent / "data" / "processed", HERE.parent / "artifacts", HERE.parent / "data" / "raw"
spec = importlib.util.spec_from_file_location("core", HERE / "04_core.py")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
SWITCH = 1914
ERAS = [(1816, 1913, "1816-1913"), (1914, 1945, "1914-1945"), (1946, 2022, "1946-2022")]
PAIRS = [("pec", "gdp", "energy and GDP"), ("pec", "milex", "energy and military spending"),
         ("irst", "milex", "iron and steel and military spending"), ("irst", "gdp", "iron and steel and GDP")]
BLUE, RED, GREY = "#2a6f97", "#bc4749", "#9a9a9a"


def state_years() -> pd.DataFrame:
    nmc, gdp = pd.read_csv(PROC / "nmc.csv"), pd.read_csv(PROC / "gdp.csv")
    d = nmc.merge(gdp[["ccode", "year", "gdp", "gdp_interpolated"]], on=["ccode", "year"], how="left")
    d["gdp_interpolated"] = d["gdp_interpolated"].fillna(False).astype(bool)
    uk = pd.read_csv(RAW / "prices" / "uk_rpi_long_run.csv", comment="#").set_index("year")["index"]
    us = pd.read_csv(RAW / "prices" / "us_cpi_long_run.csv", comment="#").set_index("year")["index"]
    d["milex_real"] = d["milex"] / np.where(d["year"] < SWITCH, d["year"].map(uk), d["year"].map(us))
    d["era"] = ""
    for lo, hi, name in ERAS:
        d.loc[d["year"].between(lo, hi), "era"] = name
    return d


def coverage(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, _, era in ERAS:
        x = d[d["era"] == era]
        rows.append({"era": era, "state_years": len(x),
                     "GDP, observed": (x["gdp"].notna() & ~x["gdp_interpolated"]).mean(),
                     "GDP, observed or filled between benchmarks": x["gdp"].notna().mean(),
                     "military spending": (x["milex"] > 0).mean(),
                     "energy consumption": (x["pec"] > 0).mean(),
                     "energy reported as zero": (x["pec"] == 0).mean(),
                     "iron and steel": (x["irst"] > 0).mean()})
    return pd.DataFrame(rows)


def agreement(d: pd.DataFrame) -> pd.DataFrame:
    """Rank correlations: between states within a year (median over years), and of
    three-year growth within states (pooled)."""
    d = d.sort_values(["ccode", "year"]).copy()
    for c in ("pec", "irst", "gdp", "milex", "milex_real"):
        lv = np.log(d[c].where(d[c] > 0))
        prev = d.groupby("ccode")[c].shift(3)
        gap = d["year"] - d.groupby("ccode")["year"].shift(3)
        g = lv - np.log(prev.where(prev > 0))
        g[gap != 3] = np.nan
        if c == "milex_real":
            g[(d["year"] >= SWITCH) & (d["year"] - 3 < SWITCH)] = np.nan
        d[f"g_{c}"] = g
    rows = []
    for a, b, label in PAIRS:
        for _, _, era in ERAS:
            x = d[(d["era"] == era) & (d[a] > 0) & (d[b] > 0)]
            if b == "gdp":
                x = x[~x["gdp_interpolated"]]
            by_year = [stats.spearmanr(g[a], g[b]).statistic for _, g in x.groupby("year") if len(g) >= 8]
            gb = "milex_real" if b == "milex" else b
            gr = x.dropna(subset=[f"g_{a}", f"g_{gb}"])
            rows.append({"pair": label, "era": era, "state_years": len(x), "years_compared": len(by_year),
                         "between_states_rank_correlation": np.median(by_year) if by_year else np.nan,
                         "growth_state_years": len(gr),
                         "three_year_growth_rank_correlation": stats.spearmanr(gr[f"g_{a}"], gr[f"g_{gb}"]).statistic if len(gr) > 20 else np.nan})
    return pd.DataFrame(rows)


def wars_agreement(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a, b, label in PAIRS:
        x = s[[f"{a}_init_logratio", f"{b}_init_logratio"]].replace([np.inf, -np.inf], np.nan).dropna()
        ra, rb = x.iloc[:, 0], x.iloc[:, 1]
        rows.append({"pair": label, "n_wars": len(x), "correlation_of_log_ratios": ra.corr(rb),
                     "same_side_stronger": (np.sign(ra) == np.sign(rb)).mean(),
                     "slope_of_second_on_first": (ra * rb).sum() / (ra ** 2).sum(),
                     "median_abs_log2_ratio_first": (ra.abs() / np.log(2)).median(),
                     "median_abs_log2_ratio_second": (rb.abs() / np.log(2)).median()})
    return pd.DataFrame(rows)


def outcomes(s: pd.DataFrame) -> pd.DataFrame:
    d = s[s["decided"]].copy()
    for c in ("pec", "irst", "gdp", "milex"):
        d[f"{c}_init_logratio"] = d[f"{c}_init_logratio"].replace([np.inf, -np.inf], np.nan)
    rows = []

    def add(sample: pd.DataFrame, col: str, measure: str, wars: str) -> None:
        x = sample.dropna(subset=[col]).rename(columns={col: "x_init_logratio"})
        core.NAMES["x"] = measure
        st = core.stronger(x, "x", wars)
        lg = core.logit(x, ["x"], measure, wars)
        est = lg[1] if len(lg) > 1 else {}
        rows.append({"measure": measure, "wars": wars, "n_wars": st["n_wars"], "stronger_side_won": st["share"],
                     "p_vs_half": st["p"], "odds_ratio_per_doubling": est.get("estimate", np.nan),
                     "ci_low": est.get("ci_low", np.nan), "ci_high": est.get("ci_high", np.nan), "p": est.get("p", np.nan)})

    for money, proxy, mname, pname in (("gdp", "pec", "GDP", "energy consumption"),
                                       ("milex", "pec", "military spending", "energy consumption"),
                                       ("milex", "irst", "military spending", "iron and steel")):
        m, p = f"{money}_init_logratio", f"{proxy}_init_logratio"
        both = d.dropna(subset=[m, p])
        only = d[d[m].isna() & d[p].notna()]
        slope = (both[m] * both[p]).sum() / (both[p] ** 2).sum()
        d["filled"] = d[m].fillna(d[p] * slope)
        add(both, m, mname, f"wars with both {mname} and {pname}")
        add(both, p, pname, f"wars with both {mname} and {pname}")
        add(only, p, pname, f"wars with {pname} but no {mname}")
        add(d, m, mname, f"all wars with {mname}")
        add(d, "filled", f"{mname}, with {pname} where it is missing", "all wars with either")
    core.NAMES.pop("x", None)
    return pd.DataFrame(rows)


def figure(s: pd.DataFrame) -> None:
    x = s[["pec_init_logratio", "gdp_init_logratio", "decided", "init_won"]].replace([np.inf, -np.inf], np.nan).dropna()
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    for label, sel, color in (("initiator won", x["decided"] & (x["init_won"] == 1), RED),
                              ("target won", x["decided"] & (x["init_won"] == 0), BLUE), ("no decision", ~x["decided"], GREY)):
        ax.scatter(x[sel]["pec_init_logratio"] / np.log(2), x[sel]["gdp_init_logratio"] / np.log(2), color=color, s=22, label=label)
    lim = (-9, 9)
    ax.plot(lim, lim, color="k", lw=0.8, ls="--")
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ticks = [-8, -6, -4, -2, 0, 2, 4, 6, 8]
    labels = [f"{2 ** abs(t):g}x" if t >= 0 else f"1/{2 ** abs(t):g}" for t in ticks]
    ax.set_xlim(lim), ax.set_ylim(lim)
    ax.set_xticks(ticks), ax.set_xticklabels(labels), ax.set_yticks(ticks), ax.set_yticklabels(labels)
    ax.set_xlabel("energy consumption, initiator's side over target's")
    ax.set_ylabel("GDP, initiator's side over target's")
    ax.set_title(f"Energy and GDP ratios in {len(x)} wars (dashed: equal)")
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(ART / "fig_energy_vs_gdp.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    d, s = state_years(), core.load()
    for name, tab in (("energy_coverage", coverage(d)), ("energy_agreement", agreement(d)),
                      ("energy_wars", wars_agreement(s)), ("energy_outcomes", outcomes(s))):
        tab.to_csv(ART / f"{name}.csv", index=False)
        print(f"\n{name}\n", tab.round(3).to_string(index=False))
    figure(s)
    print("""
Caveats
- Coverage: energy is recorded as zero for many states before 1914 (no commercial coal use),
  and a side with zero energy has no ratio. Iron and steel is zero for most states in every era.
- Coding: energy consumption counts commercial fuels only; an agrarian state with a large
  population has a GDP and an army but almost no measured energy, so energy ratios are more
  extreme than GDP ratios and overstate industrial powers.
- Unobservable: energy measures industrial capacity, not how much of it goes to the military,
  so it stands in for the size of the economy rather than for military spending as a choice.""")


if __name__ == "__main__":
    main()
