"""Sabotage step 19: do democracies and autocracies differ in how brazen their deniable acts are, and in how they are exposed?

Design fixed in conflict-9q8 before the four newer lists (France, Ukraine outside its war with Russia, the United
Kingdom, the United States) were opened. They were compiled under the same brief as the other eight.

Sample: every row of the twelve lists that is not flagged as a weak link or as not aimed at another state, one per
campaign, INCLUDING acts attributed only by the press (step 14 keeps officially attributed acts only; here who
attributes is an outcome). The regime of a sender is V-Dem's electoral democracy index in the year of the act, 0.5
or more counting as a democracy; a sender's label is the majority over its acts.

Per sender, shares over its acts. Fixed before detection: `violent` (tier A, violence to persons); `force_used`
(tier A or B among acts that were carried out and are not mere preparation); `own_officers` (among acts with a known
kind of perpetrator). After: `official` (attributed by an official body or a court of any state); `backed` (that
attribution comes with arrests, charges, a conviction or a court finding; added after the coders' reports, before the
data were opened); `named_by_target`; `arrests`; `caught_beforehand` (foiled, among tiers A and B); `denied`;
`later_admitted`.

Tests (H1 violent, H2 official, H3 arrests, H4 later admitted): difference between the mean share of democratic and of
autocratic senders, p from every way of handing the regime labels to the senders (exact, two-sided), with the rank
correlation against the index and the difference with each sender left out. Regime is fixed within a sender, so the
sample is the senders. The same three comparisons are repeated inside democratic and inside autocratic host states.

One comparison was added after the results were seen and is marked so: the share of a sender's acts on the soil of a democracy.

Writes data/processed/acts_twelve_senders.csv, artifacts/regime_senders.csv, regime_tests.csv, regime_host_fixed.csv, fig_regime_hosts.png,
fig_regime_violent.png, fig_regime_backed.png.
"""
from __future__ import annotations

import importlib
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
RAW, PROC, ART = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "artifacts"
NEW = ["france", "ukraine", "united_kingdom", "united_states"]
LINE, MIN_ACTS = 0.5, 3
BEFORE, AFTER = ["violent", "force_used", "own_officers"], ["official", "backed", "named_by_target", "arrests", "caught_beforehand", "denied", "later_admitted"]
TESTS = [("H1", "violent", "autocratic senders have the higher share of violent acts"), ("H2", "official", "democratic senders have the lower share of officially attributed acts"),
         ("H3", "arrests", "democratic senders have the lower share of acts with arrests"), ("H4", "later_admitted", "democratic senders have the higher share of acts later admitted")]


def acts() -> pd.DataFrame:
    """All twelve lists with step 14's derived columns (same code, the four newer lists added)."""
    s14 = importlib.import_module("14_merge_senders")
    old = list(s14.SENDERS)
    s14.SENDERS = old + NEW
    d = pd.concat([s14.russia(), s14.senders()], ignore_index=True)
    s14.SENDERS = old
    f = pd.read_csv(RAW / "handcoded_senders" / "flags.csv", comment="#", dtype=str)
    for flag in ("weak_link", "not_another_state"):
        d[flag] = d["event_id"].isin(f.loc[f["flag"] == flag, "event_id"])
    d["unit"] = d["event_id"].map(f[f["flag"] == "campaign"].set_index("event_id")["campaign"]).fillna(d["event_id"])
    a = pd.read_csv(RAW / "handcoded_senders" / "attribution_source.csv", dtype=str).set_index("event_id")
    d["official"] = d["attribution_level"].isin(["official_definite", "official_suspected", "court"])
    rus = d["sender"] == "Russia"
    d["named_by_target"] = np.where(rus, d["official"], d["event_id"].map(a["target_named_sender_state"]).eq("yes"))
    missing = sorted(set(d.loc[~rus, "event_id"]) - set(a.index))
    assert not missing, f"no attribution coding for {missing[:8]}"
    for c in ("incident_date", "arrest_date", "charge_or_trial_date", "conviction_date"):
        d[c] = pd.to_datetime(d[c], format="%Y-%m-%d", errors="coerce")
    d["year"] = d["incident_date"].dt.year
    d["arrests"] = d["arrest_date"].notna() | (pd.to_numeric(d["arrests_n"], errors="coerce") > 0)
    d["backed"] = d["official"] & (d["arrests"] | d["charge_or_trial_date"].notna() | d["conviction_date"].notna() | d["attribution_level"].eq("court"))
    d = d[~d["weak_link"] & ~d["not_another_state"]].sort_values(["sender", "incident_date", "event_id"]).drop_duplicates("unit").reset_index(drop=True)

    v = pd.read_csv(RAW / "regime_vdem_owid" / "electoral-democracy-index.csv").rename(columns={"electdem_vdem__estimate_best": "dem"}).dropna(subset=["dem"])
    look, last = v.set_index(["entity", "year"])["dem"], int(v["year"].max())
    assert set(d["sender"]) <= set(v["entity"]), sorted(set(d["sender"]) - set(v["entity"]))
    d["sender_index"] = [look.get((s, int(min(y, last))), np.nan) if pd.notna(y) else np.nan for s, y in zip(d["sender"], d["year"])]
    d["host_index"] = importlib.import_module("15_across_senders").regime(d)
    d["host"] = np.select([d["host_index"] >= LINE, d["host_index"] < LINE], ["democratic host", "autocratic host"], "unknown")

    done = (d["tier"] != "D") & (d["foiled"].fillna("") != "yes")
    known = d["perpetrator_type"].fillna("").isin(["intelligence_officers", "armed_forces", "recruited_locals", "criminal_proxies", "militant_proxies", "vessel_crew"])
    coded = (d["sender"] != "Russia").to_numpy()             # the Russian list has no coding of foiled plots or of the sender's stance
    d["violent"] = (d["tier"] == "A").astype(float)
    d["force_used"] = np.where(done, d["tier"].isin(["A", "B"]).astype(float), np.nan)
    d["own_officers"] = np.where(known, d["perpetrator_type"].isin(["intelligence_officers", "armed_forces"]).astype(float), np.nan)
    d["caught_beforehand"] = np.where(coded & d["tier"].isin(["A", "B"]), (d["foiled"] == "yes").astype(float), np.nan)
    d["denied"] = np.where(coded, (d["sender_acknowledged"] == "denied").astype(float), np.nan)
    d["later_admitted"] = np.where(coded, (d["sender_acknowledged"] == "later_admitted").astype(float), np.nan)
    for c in ("official", "backed", "named_by_target", "arrests"):
        d[c] = d[c].astype(float)
    return d


def by_sender(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("sender")
    s = g.agg(acts=("unit", "size"), index=("sender_index", "mean"), share_of_acts_in_democratic_years=("sender_index", lambda x: (x >= LINE).mean()),
              press_only=("official", lambda x: 1 - x.mean()), democratic_hosts=("host", lambda x: (x == "democratic host").mean()))
    for c in BEFORE + AFTER:
        s[c] = g[c].mean()
        s[f"n_{c}"] = g[c].count()
    s.insert(1, "regime", np.where(s["share_of_acts_in_democratic_years"] > 0.5, "democracy", "autocracy"))
    return s.reset_index()


def exact(share: np.ndarray, dem: np.ndarray) -> tuple[float, float, int]:
    """Mean share of democracies minus autocracies; two-sided p over every assignment of that many democracy labels."""
    n, k = len(share), int(dem.sum())
    obs = share[dem].mean() - share[~dem].mean()
    total, hits = 0, 0
    for pick in combinations(range(n), k):
        m = np.zeros(n, bool)
        m[list(pick)] = True
        hits += abs(share[m].mean() - share[~m].mean()) >= abs(obs) - 1e-12
        total += 1
    return obs, hits / total, total


def test(s: pd.DataFrame, col: str) -> dict:
    s = s[s[f"n_{col}"] >= MIN_ACTS]
    share, dem = s[col].to_numpy(float), (s["regime"] == "democracy").to_numpy()
    if dem.sum() < 2 or (~dem).sum() < 2:
        return {"senders": len(s), "democracies": int(dem.sum())}
    obs, p, total = exact(share, dem)
    out = [exact(np.delete(share, i), np.delete(dem, i))[0] for i in range(len(s))]
    worst = int(np.argmax(np.abs(np.array(out) - obs)))
    rho = stats.spearmanr(s["index"], share)
    return {"senders": len(s), "democracies": int(dem.sum()), "democracies_mean": share[dem].mean(), "autocracies_mean": share[~dem].mean(), "difference": obs, "p": p,
            "arrangements": total, "rank_correlation_with_index": rho.statistic, "p_rank": rho.pvalue, "left_out_lowest": min(out), "left_out_highest": max(out),
            "sender_whose_removal_moves_it_most": s["sender"].iloc[worst], "sign_survives_every_removal": bool(all(np.sign(x) == np.sign(obs) for x in out))}


def figures(s: pd.DataFrame) -> None:
    s = s.sort_values("index")
    colour = np.where(s["regime"] == "democracy", "#2a78d6", "#eb6834")
    for col, label, name in (("democratic_hosts", "share of the sender's listed acts on the soil of a democracy", "fig_regime_hosts.png"),
                             ("violent", "share of the sender's listed acts that are violence to persons", "fig_regime_violent.png"),
                             ("backed", "share of acts with an official attribution backed by arrests, charges or a court", "fig_regime_backed.png")):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.barh([f"{a} ({n})" for a, n in zip(s["sender"], s["acts"])], s[col], color=colour)
        ax.set_xlim(0, 1)
        ax.set_xlabel(label)
        ax.set_title("Senders ordered from least to most democratic (acts listed in brackets)\nblue: democracy in most years of its acts; orange: autocracy", fontsize=9)
        fig.savefig(ART / name, dpi=150, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    d = acts()
    d.drop(columns=["notes"]).to_csv(PROC / "acts_twelve_senders.csv", index=False)
    s = by_sender(d)

    rows = [{"hypothesis": h, "claim": claim, "measure": col, **test(s, col)} for h, col, claim in TESTS]
    rows += [{"hypothesis": "described", "claim": "", "measure": col, **test(s, col)} for col in BEFORE + AFTER if col not in [t[1] for t in TESTS]]
    s["n_democratic_hosts"] = s["sender"].map(d[d["host"] != "unknown"].groupby("sender").size()).fillna(0).astype(int)
    hosts = by_sender(d[d["host"] != "unknown"]).set_index("sender")["democratic_hosts"]
    s["democratic_hosts"] = s["sender"].map(hosts)             # share among acts whose host has a democracy score
    rows.append({"hypothesis": "added after the results", "claim": "democratic senders act less often on the soil of democracies", "measure": "democratic_hosts", **test(s, "democratic_hosts")})
    t = pd.DataFrame(rows)
    four = t["hypothesis"].isin([h for h, _, _ in TESTS])
    t.loc[four, "p_adjusted"] = multipletests(t.loc[four, "p"], method="fdr_bh")[1]
    t.loc[four, "p_any_dependence"] = multipletests(t.loc[four, "p"], method="fdr_by")[1]
    t.to_csv(ART / "regime_tests.csv", index=False)
    s.to_csv(ART / "regime_senders.csv", index=False)
    figures(s)

    fixed = []
    for host, part in d[d["host"] != "unknown"].groupby("host"):
        sh = by_sender(part).drop(columns="regime").merge(s[["sender", "regime"]], on="sender")
        for h, col, _ in TESTS[:3]:
            fixed.append({"host": host, "hypothesis": h, "measure": col, **{k: v for k, v in test(sh, col).items() if k in ("senders", "democracies", "democracies_mean", "autocracies_mean", "difference", "p")}})
    fixed = pd.DataFrame(fixed)
    both = fixed.dropna(subset=["difference"]).groupby(["hypothesis", "measure"])["difference"].agg(["mean", "size"]).reset_index()
    for r in both[both["size"] == 2].itertuples():
        fixed.loc[len(fixed)] = {"host": "both, equal weight", "hypothesis": r.hypothesis, "measure": r.measure, "difference": r.mean}
    fixed.to_csv(ART / "regime_host_fixed.csv", index=False)

    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    show = ["sender", "regime", "acts", "index", "press_only", "democratic_hosts"] + BEFORE + AFTER
    print(s[show].sort_values("index").round(2).to_string(index=False), "\n")
    print(t.drop(columns=["claim"]).round(3).to_string(index=False), "\n")
    print(fixed.round(3).to_string(index=False))
    print(f"""
Caveats
- Coverage: twelve hand-compiled lists that their coders put at about half complete, built mostly from English-language pages;
  the four newer lists were compiled eleven days after the others. Acts a state announced as its own are outside every list by
  rule, and democracies announce more of their lethal acts abroad, so this compares deniable acts only.
- Coding: one coder per list; 'official' counts a hostile government's bare accusation the same as a court finding, which is why
  'backed' is shown beside it. The Russian list has no coding of foiled plots or of the sender's stance and is left out of those.
  A sender needs {MIN_ACTS} acts to enter a comparison. The 0.5 line is a convention; the rank correlation does not use it.
- Design: the sample is the senders. One sender can decide a result: read the left-out range. Regime shapes both what a state
  does and whether it is caught, so no difference here separates skill from effort by itself.
- Unobservable: acts never noticed or never reported, and what targets know and do not say.""")


if __name__ == "__main__":
    main()
