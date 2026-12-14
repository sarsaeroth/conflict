"""P2 step 15: does backing from outside the war change who wins?

A side's own GDP and spending leave out what others give it: American supply to Britain
before December 1941 is in no British budget. Two measures of outside backing, both taken
in the year before the war and both counting only states that did not fight in it:

- Defense pacts (COW Formal Alliances v4.1, 1816-2012): the capability (CINC) of states
  with a defense pact with any member of a side, and whether one of them was a major power.
- Signals of support from major powers (McManus and Nieman 2019, Major Protege Dataset
  v1.1, 1950-2012): a latent score built from alliances, arms transfers, troops, nuclear
  deployments, joint exercises, visits and statements. A side's score is the highest
  score any outside major power gave any of its members.

1. Outcome by whether each side had a major power behind it.
2. Does adding backers' capability to a side's own predict the winner better?
3. Upsets: when the weaker side won, was it more often backed?
4. Since 1945 many wars end with no decision: are those the wars with backed targets?
5. The same questions on the 1950-2012 support score.

Neither measure is material actually delivered: a pact is a promise, and the support
score measures signals. Both are fixed before the war and miss help that began during it.

Reads data/processed/war_sides.csv, wars.csv, nmc.csv; data/raw/alliances/, data/raw/protege/.
Writes artifacts/support_outcomes.csv, support_models.csv, support_protege.csv,
fig_support_outcomes.png.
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
PROC, ART, RAW = HERE.parent / "data" / "processed", HERE.parent / "artifacts", HERE.parent / "data" / "raw"
spec = importlib.util.spec_from_file_location("core", HERE / "04_core.py")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
# COW major powers and the years they count as such
MAJORS = {2: [(1898, 2100)], 200: [(1816, 2100)], 220: [(1816, 1940), (1945, 2100)], 255: [(1816, 1918), (1925, 1945), (1991, 2100)],
          300: [(1816, 1918)], 325: [(1860, 1943)], 365: [(1816, 1917), (1922, 2100)], 710: [(1950, 2100)],
          740: [(1895, 1945), (1991, 2100)]}
BLUE, RED, GREY = "#2a6f97", "#bc4749", "#9a9a9a"


def is_major(c: int, y: int) -> bool:
    return any(a <= y <= b for a, b in MAJORS.get(c, []))


def build(s: pd.DataFrame) -> pd.DataFrame:
    wars, nmc = pd.read_csv(PROC / "wars.csv"), pd.read_csv(PROC / "nmc.csv")
    cinc = nmc.set_index(["ccode", "year"])["cinc"]
    al = pd.read_csv(RAW / "alliances" / "alliance_v4.1_by_directed_yearly.csv", usecols=["ccode1", "ccode2", "year", "defense"])
    al = al[al["defense"] == 1]
    pacts = al.groupby(["ccode1", "year"])["ccode2"].agg(set).to_dict()
    mp = pd.read_csv(RAW / "protege" / "Major_Protege_Dataset_v1.1.csv", usecols=["ccode1", "ccode2", "year", "mean"])
    signal = mp.set_index(["ccode2", "year", "ccode1"])["mean"].sort_index()
    last_pact_year, first_signal, last_signal = int(al["year"].max()), int(mp["year"].min()), int(mp["year"].max())
    rows = []
    for r in s.itertuples():
        g, y = wars[wars["war_num"] == r.war_num], r.start_year - 1
        fighting = set(g["ccode"])
        row = {"war_num": r.war_num}
        for label, is_init in (("init", True), ("target", False)):
            members = sorted(set(g[(g["side"] == r.initiator_side) == is_init]["ccode"]))
            own = sum(cinc.get((c, y), 0) for c in members)
            row[f"own_{label}"] = own
            if y <= last_pact_year:
                backers = sorted(set().union(*[pacts.get((c, y), set()) for c in members]) - fighting)
                row[f"backing_{label}"] = sum(cinc.get((b, y), 0) for b in backers)
                row[f"major_backer_{label}"] = any(is_major(b, y) for b in backers)
                row[f"n_backers_{label}"] = len(backers)
            if first_signal <= y <= last_signal:
                scores = [signal.get((c, y, m)) for c in members for m in MAJORS if m not in fighting and is_major(m, y)]
                scores = [v for v in scores if v is not None]
                row[f"signal_{label}"] = max(scores) if scores else np.nan
        rows.append(row)
    return s.merge(pd.DataFrame(rows), on="war_num")


def share_row(group: str, x: pd.Series, **extra) -> dict:
    k, n = int(x.sum()), len(x)
    ci = stats.binomtest(k, n).proportion_ci() if n else None
    return {"group": group, "n_wars": n, "initiator_won": k, "share": k / n if n else np.nan,
            "ci_low": ci.low if n else np.nan, "ci_high": ci.high if n else np.nan, **extra}


def fisher(a: pd.Series, b: pd.Series) -> float:
    return stats.fisher_exact([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])[1]


def outcomes(d: pd.DataFrame) -> pd.DataFrame:
    dec = d[d["decided"]].dropna(subset=["major_backer_target"])
    rows = []
    for label, name in (("target", "target"), ("init", "initiator")):
        yes, no = dec[dec[f"major_backer_{label}"] == True]["init_won"], dec[dec[f"major_backer_{label}"] == False]["init_won"]
        p = fisher(yes, no)
        rows.append(share_row(f"{name} had a major power's defense pact", yes, question="decided wars: who won", p=p))
        rows.append(share_row(f"{name} had none", no, question="decided wars: who won", p=p))
    # upsets: the weaker side on its own capability
    dec = dec[(dec["own_init"] > 0) & (dec["own_target"] > 0)].copy()
    weak_is_init = dec["own_init"] < dec["own_target"]
    dec["weak_backed"] = np.where(weak_is_init, dec["major_backer_init"], dec["major_backer_target"]).astype(bool)
    dec["weak_won"] = np.where(weak_is_init, dec["init_won"] == 1, dec["init_won"] == 0)
    yes, no = dec[dec["weak_backed"]]["weak_won"], dec[~dec["weak_backed"]]["weak_won"]
    p = fisher(yes, no)
    for group, x in (("weaker side had a major power's defense pact", yes), ("weaker side had none", no)):
        row = share_row(group, x, question="decided wars: did the weaker side win", p=p)
        row["weaker_side_won"], row["initiator_won"] = row["initiator_won"], np.nan
        rows.append(row)
    # no decision
    allw = d.dropna(subset=["major_backer_target"])
    for era, x in (("all wars", allw), ("wars since 1945", allw[allw["start_year"] >= 1946])):
        yes, no = ~x[x["major_backer_target"] == True]["decided"], ~x[x["major_backer_target"] == False]["decided"]
        p = fisher(yes, no)
        for group, v in (("target had a major power's defense pact", yes), ("target had none", no)):
            row = share_row(group, v, question=f"{era}: ended with no decision", p=p)
            row["no_decision"], row["initiator_won"] = row["initiator_won"], np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def models(d: pd.DataFrame) -> pd.DataFrame:
    x = d[d["decided"]].dropna(subset=["backing_init", "backing_target"])
    x = x[(x["own_init"] > 0) & (x["own_target"] > 0)].copy()
    x["own"] = np.log(x["own_init"] / x["own_target"]) / np.log(2)
    x["backed"] = np.log((x["own_init"] + x["backing_init"]) / (x["own_target"] + x["backing_target"])) / np.log(2)
    x["added"] = x["backed"] - x["own"]
    rows = []
    for label, cols in (("own capability", ["own"]), ("own plus outside pact partners", ["backed"]),
                        ("own, and what pact partners add", ["own", "added"])):
        fit = sm.Logit(x["init_won"], sm.add_constant(x[cols])).fit(disp=0)
        ci = fit.conf_int()
        score = fit.predict()
        auc = stats.mannwhitneyu(score[x["init_won"] == 1], score[x["init_won"] == 0]).statistic / ((x["init_won"] == 1).sum() * (x["init_won"] == 0).sum())
        for c in cols:
            rows.append({"model": label, "term": {"own": "own capability ratio", "backed": "ratio with backers added",
                                                  "added": "what backers add to the ratio"}[c],
                         "n_wars": len(x), "odds_ratio_per_doubling": np.exp(fit.params[c]), "ci_low": np.exp(ci.loc[c, 0]),
                         "ci_high": np.exp(ci.loc[c, 1]), "p": fit.pvalues[c], "ranks_winner_above_loser": auc,
                         "wars_where_backers_change_the_ratio": int((x["added"].abs() > 1e-9).sum())})
    return pd.DataFrame(rows)


def protege(d: pd.DataFrame) -> pd.DataFrame:
    x = d.dropna(subset=["signal_target"])
    rows = []
    for result, g in x.groupby("result"):
        rows.append({"question": "target's support score by how the war ended", "group": result, "n_wars": len(g),
                     "median_target_support": g["signal_target"].median(), "median_initiator_support": g["signal_init"].median()})
    groups = [g["signal_target"].to_numpy() for _, g in x.groupby("result")]
    rows.append({"question": "target's support score by how the war ended", "group": "difference between the three (Kruskal-Wallis)",
                 "n_wars": len(x), "p": stats.kruskal(*groups).pvalue if len(groups) > 1 else np.nan})
    dec = x[x["decided"]]
    a, b = dec[dec["init_won"] == 1]["signal_target"], dec[dec["init_won"] == 0]["signal_target"]
    rows.append({"question": "decided wars: target's support where the initiator won against where it lost", "group": "Mann-Whitney",
                 "n_wars": len(dec), "median_target_support": a.median(), "median_where_initiator_lost": b.median(),
                 "p": stats.mannwhitneyu(a, b).pvalue if len(a) > 1 and len(b) > 1 else np.nan})
    und = ~x["decided"]
    rows.append({"question": "target's support in wars with no decision against decided wars", "group": "Mann-Whitney", "n_wars": len(x),
                 "median_target_support": x[und]["signal_target"].median(), "median_where_initiator_lost": np.nan,
                 "median_decided": x[~und]["signal_target"].median(),
                 "p": stats.mannwhitneyu(x[und]["signal_target"], x[~und]["signal_target"]).pvalue})
    both = dec.dropna(subset=["signal_init"])
    if len(both) > 8:
        diff = (both["signal_init"] - both["signal_target"])
        rows.append({"question": "decided wars: initiator's support minus target's, where initiator won against lost", "group": "Mann-Whitney",
                     "n_wars": len(both), "median_target_support": diff[both["init_won"] == 1].median(),
                     "median_where_initiator_lost": diff[both["init_won"] == 0].median(),
                     "p": stats.mannwhitneyu(diff[both["init_won"] == 1], diff[both["init_won"] == 0]).pvalue})
    return pd.DataFrame(rows)


def figure(o: pd.DataFrame) -> None:
    x = o[o["question"] == "decided wars: who won"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    labels = [f"{r.group} (n={r.n_wars})" for r in x.itertuples()]
    ax.barh(labels[::-1], x["share"][::-1], color=[GREY, RED, GREY, BLUE],
            xerr=[(x["share"] - x["ci_low"])[::-1], (x["ci_high"] - x["share"])[::-1]], ecolor="k", capsize=3)
    ax.axvline(0.5, color="k", ls="--", lw=1)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of decided wars the initiator won")
    ax.set_title("Outcome by outside backing (defense pact with a major power not in the war)")
    fig.savefig(ART / "fig_support_outcomes.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    d = build(core.load())
    tabs = {"support_outcomes": outcomes(d), "support_models": models(d), "support_protege": protege(d)}
    for name, tab in tabs.items():
        tab.to_csv(ART / f"{name}.csv", index=False)
        print(f"\n{name}\n", tab.round(3).to_string(index=False))
    figure(tabs["support_outcomes"])
    print("""
Caveats
- Coverage: defense pacts to 2012; the support score covers 1950-2012, about thirty wars.
- Coding: a pact or a signal is a promise, not arms delivered, and both are measured before
  the war. Aid that began once the fighting started (Lend-Lease) is not captured. A backer
  that entered the war is a participant and is already in the side's own totals.
- Unobservable: backing deters. Wars against well-backed targets that never happened are
  not here, so the backed targets that were attacked anyway are the ones whose backing was
  doubted or outweighed.""")


if __name__ == "__main__":
    main()
