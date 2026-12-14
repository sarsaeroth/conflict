"""P2 step 13: does a pre-war build-up change who wins?

Kennedy's Why England Slept argues that Britain rearmed too late: what counts on the day
is the stock of arms and industry built over years, not the budget of the last one. If
that holds across wars, then for two sides with the same spending ratio on the eve of
war, the side that had been ahead for longer should do better, and a late spurt should
count for less than its size.

For each decided war the spending ratio (initiator's side over target's) is taken in the
year before the war and again three and five years earlier. Both sides are measured in
the same year, so prices and the 1913/14 change of currency cancel. A side's total is
kept when members with data in both years hold 90% of its capability.

1. Old ratio against new: a logit of the initiator winning on the eve-of-war ratio and
   the shift in the ratio over the preceding years. A shift coefficient of 1 means only
   the latest ratio matters; below 1, that a late gain counts for less than a
   long-standing one; above 1, that momentum adds something.
2. Groups: how often the initiator won when the balance had been moving its way and when
   it had been moving toward the target; and how targets that closed the gap fared.
3. The same for armed forces, energy use and iron and steel.

Reads data/processed/war_sides.csv, wars.csv, nmc.csv.
Writes artifacts/buildup_models.csv, buildup_groups.csv, fig_buildup_outcome.png.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

HERE = Path(__file__).resolve().parent
PROC, ART = HERE.parent / "data" / "processed", HERE.parent / "artifacts"
spec = importlib.util.spec_from_file_location("core", HERE / "04_core.py")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
COVERAGE = 0.9
INDICATORS = {"milex": "military spending", "milper": "military personnel", "pec": "energy consumption",
              "irst": "iron and steel"}
BLUE, RED, GREY = "#2a6f97", "#bc4749", "#9a9a9a"


def shifts(s: pd.DataFrame) -> pd.DataFrame:
    """Log ratio initiator/target at t-1, t-4 and t-6 for each war, on a fixed set of members."""
    wars, nmc = pd.read_csv(PROC / "wars.csv"), pd.read_csv(PROC / "nmc.csv")
    sy = nmc.set_index(["ccode", "year"])
    rows = []
    for r in s.itertuples():
        g = wars[wars["war_num"] == r.war_num]
        row = {"war_num": r.war_num}
        for ind in INDICATORS:
            for h in (3, 5):
                y1, y0 = r.start_year - 1, r.start_year - 1 - h
                tot = {}
                for side_is_init in (True, False):
                    members = sorted(set(g[(g["side"] == r.initiator_side) == side_is_init]["ccode"]))
                    have = [c for c in members if (c, y1) in sy.index and (c, y0) in sy.index
                            and sy.at[(c, y1), ind] > 0 and sy.at[(c, y0), ind] > 0]
                    cinc_all = sum(sy.at[(c, y1), "cinc"] for c in members if (c, y1) in sy.index)
                    cinc_have = sum(sy.at[(c, y1), "cinc"] for c in have)
                    if have and cinc_all > 0 and cinc_have / cinc_all >= COVERAGE:
                        tot[side_is_init] = (sum(sy.at[(c, y1), ind] for c in have), sum(sy.at[(c, y0), ind] for c in have))
                if len(tot) == 2:
                    new = np.log(tot[True][0] / tot[False][0])
                    old = np.log(tot[True][1] / tot[False][1])
                    row[f"{ind}_new_{h}"], row[f"{ind}_shift_{h}"] = new, new - old
        rows.append(row)
    return s.merge(pd.DataFrame(rows), on="war_num")


def models(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ind, name in INDICATORS.items():
        for h in (3, 5):
            for sample, x in (("all decided wars", d), ("wars under a year", d[d["days"] < 365])):
                x = x.dropna(subset=[f"{ind}_new_{h}", f"{ind}_shift_{h}"])
                X = sm.add_constant(pd.DataFrame({"new": x[f"{ind}_new_{h}"], "shift": x[f"{ind}_shift_{h}"]}) / np.log(2))
                row = {"indicator": name, "shift_over_years": h, "wars": sample, "n_wars": len(x),
                       "median_abs_shift_ratio": np.exp(x[f"{ind}_shift_{h}"].abs().median()),
                       "correlation_old_new": (x[f"{ind}_new_{h}"] - x[f"{ind}_shift_{h}"]).corr(x[f"{ind}_new_{h}"])}
                try:
                    fit = sm.Logit(x["init_won"], X).fit(disp=0)
                    ci = fit.conf_int()
                    # In log-odds, the weight on the shift relative to the eve-of-war ratio: with
                    # logit = a + b*new + c*shift, the old ratio carries -c and the new one b + c.
                    row.update({"odds_ratio_eve_of_war_ratio": np.exp(fit.params["new"]), "p_eve": fit.pvalues["new"],
                                "odds_ratio_shift": np.exp(fit.params["shift"]), "ci_low": np.exp(ci.loc["shift", 0]),
                                "ci_high": np.exp(ci.loc["shift", 1]), "p_shift": fit.pvalues["shift"]})
                except Exception as e:  # separation in a small sample
                    row["note"] = type(e).__name__
                rows.append(row)
    return pd.DataFrame(rows)


def share(k: int, n: int) -> dict:
    ci = stats.binomtest(k, n).proportion_ci() if n else None
    return {"n_wars": n, "initiator_won": k, "share": k / n if n else np.nan,
            "ci_low": ci.low if n else np.nan, "ci_high": ci.high if n else np.nan}


def groups(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ind, name in INDICATORS.items():
        x = d.dropna(subset=[f"{ind}_shift_3"])
        x = x[x[f"{ind}_shift_3"] != 0]
        toward_init = x[f"{ind}_shift_3"] > 0
        a, b = x[toward_init]["init_won"], x[~toward_init]["init_won"]
        p = stats.fisher_exact([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])[1]
        rows.append({"indicator": name, "group": "balance moved toward the initiator", **share(int(a.sum()), len(a)), "p": p})
        rows.append({"indicator": name, "group": "balance moved toward the target", **share(int(b.sum()), len(b)), "p": p})
        # targets that were behind on the eve of war: did closing the gap help?
        behind = x[x[f"{ind}_new_3"] > 0]
        closing = behind[f"{ind}_shift_3"] < 0
        a, b = behind[closing]["init_won"], behind[~closing]["init_won"]
        if len(a) and len(b):
            p = stats.fisher_exact([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])[1]
            rows.append({"indicator": name, "group": "weaker target that had been closing the gap", **share(int(a.sum()), len(a)), "p": p})
            rows.append({"indicator": name, "group": "weaker target that had been falling further behind", **share(int(b.sum()), len(b)), "p": p})
    return pd.DataFrame(rows)


def figure(g: pd.DataFrame) -> None:
    x = g[g["indicator"] == "military spending"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    labels = [f"{r.group} (n={r.n_wars})" for r in x.itertuples()]
    ax.barh(labels[::-1], x["share"][::-1], color=[GREY, GREY, BLUE, RED],
            xerr=[(x["share"] - x["ci_low"])[::-1], (x["ci_high"] - x["share"])[::-1]], ecolor="k", capsize=3)
    ax.axvline(0.5, color="k", ls="--", lw=1)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of decided wars the initiator won")
    ax.set_title("Outcome by how the spending balance moved in the three years before")
    fig.savefig(ART / "fig_buildup_outcome.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    s = core.load()
    d = shifts(s[s["decided"]])
    m, g = models(d), groups(d)
    m.to_csv(ART / "buildup_models.csv", index=False)
    g.to_csv(ART / "buildup_groups.csv", index=False)
    print(m.round(3).to_string(index=False))
    print(g.round(3).to_string(index=False))
    figure(g)
    print("""
Caveats
- Coverage: needs spending for both sides in two years, which leaves about fifty wars.
- Coding: flows, not stocks. Budgets say nothing about what was bought, and arms supplied or
  financed from outside (American supply to Britain) are not in the recipient's spending.
- Unobservable: a build-up is a choice made by states that expect war, so sides that rearm
  differ from sides that do not in ways the ratio cannot show.
- The old and new ratios are closely correlated, so their separate weights are imprecise.""")


if __name__ == "__main__":
    main()
