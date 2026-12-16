"""Markets step 25: did bond markets know who would win?

The project's first question. Wars are from Correlates of War (economy/ step 01), bonds from step 24. A war is used if, in the four months
before its first month, a bond was priced for a member of each side (members that joined in the first 31 days). That leaves 22 wars, 1851-1956.

Every price change follows the same bond: log of its later price over its own last price before the war, then the median over a
country's bonds, then the mean over a side's priced members. 'Lead' is the winner's change minus the loser's.

Tests, fixed before any price move was looked at (rows marked 'added' came later):
1. Level: the side with the lower yield (coupon over price) before the war wins.
2. Outbreak: the side whose bonds did better by the first price 1 to 3 months after the opening month wins.
3. During the war: the same at 3, 6 and 12 months and in the last months before the end; and whether the winner's lead grew after the outbreak.
   The months after the end are a sanity check: by then the result is known.
4. All wars with at least one side priced: each belligerent's change against the median of countries not in that war, winners against losers.
   Added after a first look: the same without governments that had disowned the debt being traded (Soviet Russia from 1918, the People's
   Republic of China from 1949). Three of the losers are one set of Russian bonds falling for that reason in 1918-1920. Also with two or
   more bonds a side, and leaving out one war at a time.
5. GDP, military spending and overall capability (CINC) on the same wars, for comparison.

Shares right are tested with the two-sided exact binomial; average leads by flipping the sign of whole wars (10,000 draws).

Reads data/raw/bonds/ and economy/data/processed/ (wars.csv, war_sides.csv: run economy steps 00 and 01 first).
Writes artifacts/bond_tests.csv, fig_bonds_winners.png and bond_wars.csv (git-ignored: it copies Correlates of War's winners by war).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
ART, WARS = ROOT / "artifacts", ROOT.parent / "economy" / "data" / "processed"
N_PERM, BEFORE = 10_000, 4
NAMES = {"Prussia": "Germany", "Austria-Hungary": "Austria", "Ottoman Empire": "Turkey", "USSR": "Russia", "Serbia": "Yugoslavia"}
REPUDIATED = {"Manchurian", "Soviet Invasion of Hungary"}
POINTS = ["outbreak", "3 months", "6 months", "12 months", "last months of the war", "after the end"]


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    b = pd.read_csv(ROOT / "data" / "raw" / "bonds" / "returns_prices.tab", sep="\t", low_memory=False, usecols=["country", "bond_ID", "y", "m", "price", "pbid", "pask", "coupon"])
    b["px"] = b["price"].fillna((b["pbid"] + b["pask"]) / 2)
    b = b[b["px"] > 0].copy()
    b["t"] = (b["y"] * 12 + b["m"]).astype(int)
    w = pd.read_csv(WARS / "wars.csv")
    w["country"] = w["state"].replace(NAMES)
    for c in ("start_date", "end_date"):
        w[c] = pd.to_datetime(w[c], errors="coerce")
    first = w.groupby("war_num")["start_date"].transform("min")
    w["everyone"] = w.groupby("war_num")["country"].transform(lambda s: "|".join(sorted(set(s))))
    w = w[(w["start_date"] - first).dt.days <= 31].copy()
    month = lambda d: d.dt.year * 12 + d.dt.month
    w["t0"] = month(w.groupby("war_num")["start_date"].transform("min"))
    w["t1"] = month(w.groupby("war_num")["end_date"].transform("max"))
    return b, w


def windows(t0: int, t1: int) -> dict[str, tuple[int, int, str]]:
    """First month, last month, and which price in between to take. A point inside the war must lie after the opening month and before the closing one."""
    out = {"outbreak": (t0 + 1, t0 + 3, "first")}
    for k in (3, 6, 12):
        if t0 + k < t1:
            out[f"{k} months"] = (max(t0 + 1, t0 + k - 1), min(t0 + k + 1, t1 - 1), "last")
    if t1 - 1 >= t0 + 1:
        out["last months of the war"] = (max(t0 + 1, t1 - 3), t1 - 1, "last")
    out["after the end"] = (t1 + 1, t1 + 3, "first")
    return out


def changes(b: pd.DataFrame, t0: int, t1: int) -> pd.DataFrame:
    """Country by point: median log change of its bonds since their last price before the war; and the yield then."""
    base = b[b["t"].between(t0 - BEFORE, t0 - 1)].sort_values("t", kind="stable").groupby("bond_ID").tail(1).set_index("bond_ID")
    out = {"yield before": (100 * base["coupon"] / base["px"]).groupby(base["country"]).median()}
    for name, (lo, hi, which) in windows(t0, t1).items():
        x = b[b["t"].between(lo, hi) & b["bond_ID"].isin(base.index)].sort_values("t", kind="stable").groupby("bond_ID")
        x = (x.head(1) if which == "first" else x.tail(1)).set_index("bond_ID")
        out[name] = np.log(x["px"] / base["px"].reindex(x.index)).groupby(x["country"]).median()
    return pd.DataFrame(out)


def share(label: str, lead: pd.Series) -> dict:
    v = lead.dropna()
    v = v[v.abs() > 1e-12]
    right = int((v > 0).sum())
    ci = stats.binomtest(right, len(v)).proportion_ci(method="wilson")
    return {"test": label, "wars": len(v), "right": right, "estimate": right / len(v), "ci_low": ci.low, "ci_high": ci.high, "p": stats.binomtest(right, len(v)).pvalue}


def mean(label: str, lead: pd.Series, rng: np.random.Generator) -> dict:
    v = lead.dropna().to_numpy()
    null = (rng.choice([-1.0, 1.0], (N_PERM, len(v))) * v).mean(1)
    boot = v[rng.integers(0, len(v), (N_PERM, len(v)))].mean(1)
    return {"test": label, "wars": len(v), "estimate": v.mean(), "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5), "p": (1 + (np.abs(null) >= abs(v.mean()) - 1e-12).sum()) / (N_PERM + 1)}


def against_neutrals(label: str, z: pd.DataFrame, p: str, rng: np.random.Generator) -> dict:
    """Winners minus losers. Within a two-sided war the labels are swapped together; a side alone in its war draws its label from the other lone sides."""
    z = z.dropna(subset=[p])
    v, won = z[p].to_numpy(), z["won"].to_numpy()
    d = v[won].mean() - v[~won].mean()
    code = pd.factorize(z["war_num"])[0]
    pair = np.bincount(code)[code] == 2
    null = np.empty(N_PERM)
    for k in range(N_PERM):
        lab = won.copy()
        lab[pair] = won[pair] ^ (rng.random(code.max() + 1) < 0.5)[code[pair]]
        lab[~pair] = rng.permutation(won[~pair])
        null[k] = v[lab].mean() - v[~lab].mean()
    groups = [np.flatnonzero(code == k) for k in range(code.max() + 1)]
    boot = []
    for _ in range(2000):
        i = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        boot.append(v[i][won[i]].mean() - v[i][~won[i]].mean())
    return {"test": label, "wars": z["war_num"].nunique(), "estimate": d, "ci_low": np.nanpercentile(boot, 2.5), "ci_high": np.nanpercentile(boot, 97.5),
            "p": (1 + (np.abs(null - null.mean()) >= abs(d - null.mean()) - 1e-12).sum()) / (N_PERM + 1)}


def build(b: pd.DataFrame, w: pd.DataFrame, more: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per two-sided war, and one row per priced side. `more` (step 27) holds prices used only for a country at war that b lacks."""
    everything, sides, wars = b, [], []
    for num, g in w.groupby("war_num", sort=True):
        t0, t1 = int(g["t0"].iloc[0]), int(g["t1"].iloc[0])
        if t0 > 1980 * 12:
            continue
        b = everything
        if more is not None:
            priced = set(b.loc[b["t"].between(t0 - BEFORE, t0 - 1), "country"])
            b = pd.concat([b, more[more["country"].isin(set(g["country"]) - priced)]])
        c = changes(b, t0, t1)
        neutral = c[~c.index.isin(g["everyone"].iloc[0].split("|"))].median()
        traded = b[b["t"].between(t0 - BEFORE, t0 - 1)].groupby("country")["bond_ID"].nunique()
        got = {}
        for outcome in ("win", "lose"):
            members = [m for m in g.loc[g["outcome"] == outcome, "country"] if m in c.index]
            if members:
                got[outcome] = c.loc[members].mean()
                against = got[outcome] - neutral
                sides.append({"war_num": num, "war": g["war_name"].iloc[0], "start": g["start_year"].min(), "won": outcome == "win", "bonds": sum(traded.get(m, 0) for m in members),
                              "disowned": ("Russia" in members and t0 >= 1918 * 12) or ("China" in members and t0 > 1949 * 12 + 9), **against.reindex(POINTS)})
        if len(got) == 2:
            lead = got["win"] - got["lose"]
            wars.append({"war_num": num, "war": g["war_name"].iloc[0], "start": g["start_year"].min(), "months": t1 - t0, "winner": ", ".join(m for m in g.loc[g["outcome"] == "win", "country"] if m in c.index),
                         "loser": ", ".join(m for m in g.loc[g["outcome"] == "lose", "country"] if m in c.index), "yield_winner": got["win"]["yield before"], "yield_loser": got["lose"]["yield before"], **lead.reindex(POINTS)})
    wars, sides = pd.DataFrame(wars), pd.DataFrame(sides)
    cap = pd.read_csv(WARS / "war_sides.csv").set_index("war_num")
    for name, col in (("GDP", "gdp_logratio"), ("military spending", "milex_logratio"), ("overall capability", "cinc_logratio")):
        s = cap[col] * np.where(cap["winner_side"] == 1, 1, np.where(cap["winner_side"] == 2, -1, np.nan))
        wars[name] = wars["war_num"].map(s)
    wars["yield lead"] = wars["yield_loser"] - wars["yield_winner"]
    wars["learned"] = wars["last months of the war"] - wars["outbreak"]
    return wars, sides


def main() -> None:
    rng = np.random.default_rng(2026)
    wars, sides = build(*load())
    sound = wars[~wars["war"].isin(REPUDIATED)]

    rows = []
    for note, x in (("", wars), (", without repudiated Soviet debt", sound)):
        rows += [share(f"1 lower yield before the war wins{note}", x["yield lead"]), share(f"2 better bonds at the outbreak wins{note}", x["outbreak"]), mean(f"2 winner's average lead at the outbreak{note}", x["outbreak"], rng)]
        for p in POINTS[1:]:
            rows += [share(f"3 better bonds wins, {p}{note}", x[p]), mean(f"3 winner's average lead, {p}{note}", x[p], rng)]
        rows.append(mean(f"3 growth of the winner's lead from the outbreak to the last months{note}", x["learned"], rng))
    for p in ("outbreak", "last months of the war", "after the end"):
        z = sides.dropna(subset=[p])
        rows.append(against_neutrals(f"4 all wars, winners minus losers against neutral countries, {p}", z, p, rng))
        rows.append(against_neutrals(f"added: 4 the same, without disowned debt, {p}", z[~z["disowned"]], p, rng))
        rows.append(against_neutrals(f"added: 4 the same, two or more bonds a side, {p}", z[z["bonds"] >= 2], p, rng))
        for won_, label in ((True, "winners"), (False, "losers")):
            rows.append(mean(f"4 {label} against neutral countries, {p}", z.loc[z["won"] == won_, p], rng))
    for name in ("GDP", "military spending", "overall capability"):
        rows.append(share(f"5 larger {name} wins, same wars", wars[name]))
    z = wars[wars["military spending"].notna() & wars["outbreak"].notna()]
    for label, col in (("larger military spending", "military spending"), ("lower yield before the war", "yield lead"), ("better bonds at the outbreak", "outbreak")):
        rows.append(share(f"added: 5 {label} wins, wars with all three known", z[col]))
    one, two = z["military spending"] > 0, z["yield lead"] > 0
    only = int((one & ~two).sum()), int((two & ~one).sum())
    rows.append({"test": f"added: 5 spending against yield: right alone {only[0]} and {only[1]} times", "wars": len(z), "p": stats.binomtest(only[0], sum(only)).pvalue if sum(only) else 1.0})
    t = pd.DataFrame(rows)
    t.to_csv(ART / "bond_tests.csv", index=False)
    last = sides.dropna(subset=["last months of the war"])
    gap = lambda z: z.loc[z["won"], "last months of the war"].mean() - z.loc[~z["won"], "last months of the war"].mean()
    out = [gap(last[last["war_num"] != k]) for k in last["war_num"].unique()]

    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for won, color, label, off in ((True, "#2a6f97", "eventual winners", -0.06), (False, "#bc4749", "eventual losers", 0.06)):
        clean = sides[(sides["won"] == won) & ~sides["disowned"]]
        for k, p in enumerate(("outbreak", "last months of the war", "after the end")):
            v = clean[p].dropna().to_numpy()
            m = v[rng.integers(0, len(v), (N_PERM, len(v)))].mean(1)
            lo, hi = np.percentile(m, [2.5, 97.5])
            ax.errorbar(k + off, v.mean(), yerr=[[v.mean() - lo], [hi - v.mean()]], fmt="o", color=color, capsize=4, label=label if k == 0 else None)
            ax.annotate(f"{len(v)}", (k + off, lo), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=7, color=color)
    ax.axhline(0, color="#9a9a9a", lw=1)
    ax.set_ylim(-0.6, 0.6)
    ax.set_xlim(-0.5, 2.5)
    ax.set_xticks([0, 1, 2], ["1 to 3 months in", "last months\nof the war", "1 to 3 months\nafter the end"])
    ax.set_ylabel("log change in bond price since before the war,\nagainst neutral countries")
    ax.set_title("Bonds of countries at war, 1823-1969 (95% interval; number of sides below)", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(ART / "fig_bonds_winners.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    wars.drop(columns="war_num").to_csv(ART / "bond_wars.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 95)
    print(wars[["war", "start", "months", "winner", "loser", "yield_winner", "yield_loser", *POINTS]].round(3).to_string(index=False), "\n")
    print(t.round(4).to_string(index=False))
    print(f"\ntest 4, last months of the war, leaving out one war at a time: {min(out):+.3f} to {max(out):+.3f}")
    print("""
Caveats
- Coverage: 22 wars with both sides priced, so only a market right 17 times in 22 would stand out. Bonds are foreign-currency debt sold in London and
  New York: no Britain or United States, little France and Germany. Of 73 sides, 33 rest on one or two bonds.
- Coding: 'last months of the war' is known only afterwards, so no trader could have used it. Country names follow the bonds (Ottoman bonds count
  for Turkey, Habsburg for Austria, Serbian for Yugoslavia). Winners and losers are Correlates of War's.
- Unobservable: a bond prices the chance of being paid, not of winning. A loser can keep paying and a winner can default. A quarter of monthly
  prices equal the month before, so quotes can be stale, and exchanges closed or fixed prices in the world wars.""")


if __name__ == "__main__":
    main()
