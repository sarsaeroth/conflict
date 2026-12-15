"""Sabotage step 15: across senders, which deniable acts are named and answered?

PROVISIONAL. The sender lists (step 14) are about half to two thirds complete by their
coders' estimates. An independent blind re-check of 49 sampled acts agreed on the day of
the act in 48 and on arrests in 37 of 38 (data/raw/handcoded_senders/recheck_notes.txt),
so the coding of what is listed is sound; what is missing from the lists is the limit.

Sample: usable acts from step 14 (attributed by an official body or court of some state,
not flagged weak, each campaign counted once), eight senders.

Outcomes, all about the state that was hit:
- named: it linked the act to the sender state itself;
- answered: it took a dated or recorded step aimed at the sender (expulsion, sanctions,
  summons, protest, closure, strike);
- arrests; played down (it denied being hit, called it an accident or blamed no one).

Questions:
1. Kind of act: do naming, answering and arrests differ by tier (A violence to persons,
   B destruction, C interference without damage, D means acquired but not used)?
2. Kind of target: are democratic targets (V-Dem electoral democracy index of 0.5 or more
   in the year of the act; data/raw/regime_vdem_owid/) more likely to name and to answer,
   and autocratic targets more likely to play an act down?
3. Setting: are acts inside an armed conflict short of open war answered differently?
4. Senders: do senders differ in how often they are answered, beyond the kinds of act
   they commit?

Tests: differences in shares, with p-values from shuffling the label (tier, regime,
setting) among the acts of the same sender, so that a sender's general level cannot
produce the result; for question 4 the sender label is shuffled among acts of the same
tier. A logit of 'answered' on all of these together is given as a summary.

Writes artifacts/across_senders_rates.csv and across_senders_tests.csv.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "artifacts"
N_PERM = 10_000
ALIASES = {"Czech Republic": "Czechia", "Hong Kong (China SAR)": "Hong Kong", "Turkey": "Turkey", "United States of America": "United States"}


def regime(d: pd.DataFrame) -> pd.Series:
    v = pd.read_csv(RAW / "regime_vdem_owid" / "electoral-democracy-index.csv")
    v = v.rename(columns={"electdem_vdem__estimate_best": "dem"}).dropna(subset=["dem"])
    names = set(v["entity"])
    look = v.set_index(["entity", "year"])["dem"]
    out = []
    for target, year in zip(d["target_state"].fillna(""), d["year"]):
        vals = []
        for tok in [t.strip() for t in target.replace("multiple (", "").replace(")", "").replace(" and others", "").replace(",", ";").split(";")]:
            tok = ALIASES.get(tok, tok)
            if tok in names and pd.notna(year):
                vals.append(look.get((tok, int(min(year, 2025))), np.nan))
        out.append(np.nanmean(vals) if len(vals) and not np.all(np.isnan(vals)) else np.nan)   # several target states: their mean
    return pd.Series(out, index=d.index)


def perm_diff(x: np.ndarray, y: np.ndarray, strata: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Difference in mean of y between x==1 and x==0; p from shuffling x within strata."""
    obs = y[x == 1].mean() - y[x == 0].mean()
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    hits = 0
    for _ in range(N_PERM):
        xs = x.copy()
        for g in groups:
            xs[g] = rng.permutation(x[g])
        sim = y[xs == 1].mean() - y[xs == 0].mean()
        hits += abs(sim) >= abs(obs) - 1e-12
    return obs, (hits + 1) / (N_PERM + 1)


def perm_spread(labels: np.ndarray, y: np.ndarray, strata: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Spread of group shares of y across labels (weighted variance of group means); p from shuffling labels within strata."""
    def stat(lab: np.ndarray) -> float:
        m = y.mean()
        return sum((lab == k).sum() * (y[lab == k].mean() - m) ** 2 for k in np.unique(lab)) / len(y)
    obs = stat(labels)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    hits = 0
    for _ in range(N_PERM):
        ls = labels.copy()
        for g in groups:
            ls[g] = rng.permutation(labels[g])
        hits += stat(ls) >= obs - 1e-12
    return obs, (hits + 1) / (N_PERM + 1)


def main() -> None:
    rng = np.random.default_rng(2026)
    d = pd.read_csv(PROC / "acts_all_senders.csv")
    d = d[d["usable"]].drop_duplicates("unit").reset_index(drop=True)
    d["dem_index"] = regime(d)
    d["democracy"] = np.where(d["dem_index"].isna(), np.nan, (d["dem_index"] >= 0.5).astype(float))
    d["in_conflict"] = (d["conflict_context"].fillna("none") != "none").astype(float)
    for c in ("named_by_target", "outward_response", "arrests", "played_down"):
        d[c] = d[c].astype(float)
    d = d.rename(columns={"named_by_target": "named", "outward_response": "answered"})
    nr = d[d["sender"] != "Russia"]                     # the Russian list has no 'played down' or setting coding and names by construction

    rates = []
    for by, frame in (("tier", d), ("sender", d), ("democracy", d.dropna(subset=["democracy"])), ("in_conflict", nr)):
        g = frame.groupby(by).agg(acts=("unit", "size"), named=("named", "mean"), answered=("answered", "mean"), arrests=("arrests", "mean"),
                                  played_down=("played_down", "mean"), median_days_to_naming=("days_to_attribution", "median")).reset_index()
        g.insert(0, "split", by); g = g.rename(columns={by: "group"}); rates.append(g)
    rates = pd.concat(rates, ignore_index=True)
    rates.to_csv(ART / "across_senders_rates.csv", index=False)
    print(rates.round(2).to_string(index=False))

    T = []

    def add(q: str, label: str, frame: pd.DataFrame, xcol: str, ycol: str, strata: str = "sender") -> None:
        f = frame.dropna(subset=[xcol, ycol])
        obs, p = perm_diff(f[xcol].to_numpy(float), f[ycol].to_numpy(float), f[strata].to_numpy(), rng)
        T.append({"question": q, "test": label, "share_if_yes": f.loc[f[xcol] == 1, ycol].mean(), "share_if_no": f.loc[f[xcol] == 0, ycol].mean(), "difference": obs, "p": p, "acts": len(f)})

    d["tier_C"], d["tier_D"], d["tier_AB"] = (d["tier"] == "C").astype(float), (d["tier"] == "D").astype(float), d["tier"].isin(["A", "B"]).astype(float)
    nr = d[d["sender"] != "Russia"]
    for y in ("named", "answered", "arrests"):
        f = d[d["tier"].isin(["A", "B", "C"])]
        add("1 kind of act", f"{y}: interference (C) against violence or destruction (A, B)", f, "tier_C", y)
        f = d[d["tier"].isin(["A", "B", "D"])]
        add("1 kind of act", f"{y}: means not used (D) against violence or destruction (A, B)", f, "tier_D", y)
    for y in ("named", "answered", "arrests"):
        add("2 kind of target", f"{y}: democratic against autocratic target", d, "democracy", y)
    add("2 kind of target", "played down: democratic against autocratic target", nr, "democracy", "played_down")
    f = d.dropna(subset=["democracy", "days_to_attribution"]).assign(fast=lambda x: (x["days_to_attribution"] <= 7).astype(float))
    add("2 kind of target", "named within a week (of those named with dates): democratic against autocratic target", f, "democracy", "fast")
    add("3 setting", "answered: inside an armed conflict against outside one", nr, "in_conflict", "answered")
    add("3 setting", "named: inside an armed conflict against outside one", nr, "in_conflict", "named")
    add("3 setting", "played down: inside an armed conflict against outside one", nr, "in_conflict", "played_down")
    for y in ("answered", "named"):
        obs, p = perm_spread(d["sender"].to_numpy(), d[y].to_numpy(float), d["tier"].to_numpy(), rng)
        T.append({"question": "4 senders", "test": f"{y}: do senders differ, among acts of the same tier", "share_if_yes": np.nan, "share_if_no": np.nan, "difference": obs, "p": p, "acts": len(d)})
    t = pd.DataFrame(T)

    m = nr.dropna(subset=["democracy"]).copy()
    X = pd.concat([m[["tier_C", "tier_D", "democracy", "in_conflict", "named"]], pd.get_dummies(m["sender"], drop_first=True, dtype=float)], axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sm.Logit(m["answered"], sm.add_constant(X)).fit(disp=False, maxiter=200, cov_type="cluster", cov_kwds={"groups": pd.factorize(m["sender"] + "|" + m["target_state"].fillna(""))[0]})
    for c in ("tier_C", "tier_D", "democracy", "in_conflict", "named"):
        t.loc[len(t)] = {"question": "summary logit of answered (sender effects in; clustered by sender and target)", "test": c, "share_if_yes": np.nan, "share_if_no": np.nan,
                         "difference": r.params[c], "p": r.pvalues[c], "acts": len(m)}
    t.to_csv(ART / "across_senders_tests.csv", index=False)
    print("\n" + t.round(3).to_string(index=False))
    print(f"\nTargets with no democracy score: {sorted(set(d.loc[d['democracy'].isna(), 'target_state'].dropna()))}")
    print("""
Caveats
- Coverage: provisional lists (see the docstring); English-language and searchable sources
  favour acts against Western and democratic targets, and acts that led to court cases.
  The Russian acts come from a different list (Europe, 2022-2025).
- Coding: an act enters only if some official body attributed it, so 'named by the target'
  is high by construction and differences in it are compressed; a blank response field
  means none was found, which under-counts responses in less-reported states; 'answered'
  mixes a summons with a strike. The democracy line (0.5) is a convention.
- Design: these are associations within senders, not effects. Targets differ in what was
  done to them and by whom; with eight senders, sender-level claims cannot be tested.
- Unobservable: acts never detected, attributions made privately, responses kept quiet.
- Sixteen tests here are uncorrected; they go into step 99 with the rest.""")


if __name__ == "__main__":
    main()
