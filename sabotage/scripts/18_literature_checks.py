"""Sabotage step 18: four checks the literature reading suggested (design fixed in conflict-zdj.1.22 before running).

All four re-test claims the notebook already makes, so nothing here goes into step 99.

1. Kinds of act without what is listed only when caught: step 15's tests on acts that are neither preparation
   (tier D) nor foiled plots. Preparation and foiled plots are on the lists because someone was arrested or named.
2. Target regime within setting: step 15's democratic-against-autocratic-target tests with the label shuffled within
   sender AND setting (inside an armed conflict or not), because democracies are mostly hit in peacetime.
3. Targeting: a logit of 'at least one listed operation this month' on size, border and military aid for 31 states by
   48 months, for all operations and for violent or destructive ones, with p-values from resampling whole months
   (neighbours in a month move together) and whole states (the predictors vary only between states).
4. Moving next door: step 07's count of later acts within 180 days after an act met with an arrest within 30 days,
   counted in the same country, in its land neighbours, and in both.

Reads data/processed/ (acts_all_senders, incidents, leiden_events, leiden_event_countries, aid_country_summary).
Writes artifacts/literature_checks.csv.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT.parent / "methods")]
PROC, ART = ROOT / "data" / "processed", ROOT / "artifacts"
N_PERM = 10_000
# Land borders among the European states on the list (fixed from the map before running; sea crossings and bridges not counted).
NEIGHBOURS = {
    "Austria": {"Germany", "Czechia", "Slovakia", "Italy", "Switzerland"}, "Belgium": {"France", "Germany", "Netherlands"},
    "Bulgaria": {"Romania", "Greece"}, "Czechia": {"Germany", "Poland", "Slovakia", "Austria"}, "Denmark": {"Germany"},
    "Estonia": {"Latvia"}, "Finland": {"Sweden", "Norway"}, "France": {"Belgium", "Germany", "Switzerland", "Italy", "Spain"},
    "Germany": {"Denmark", "Poland", "Czechia", "Austria", "Switzerland", "France", "Belgium", "Netherlands"}, "Greece": {"Bulgaria"},
    "Ireland": {"United Kingdom"}, "Italy": {"France", "Switzerland", "Austria"}, "Latvia": {"Estonia", "Lithuania"},
    "Lithuania": {"Latvia", "Poland"}, "Netherlands": {"Belgium", "Germany"}, "Norway": {"Sweden", "Finland"},
    "Poland": {"Germany", "Czechia", "Slovakia", "Lithuania", "Ukraine"}, "Romania": {"Bulgaria", "Ukraine"},
    "Slovakia": {"Czechia", "Poland", "Austria", "Ukraine"}, "Spain": {"France"}, "Sweden": {"Norway", "Finland"},
    "Switzerland": {"Germany", "France", "Italy", "Austria"}, "Ukraine": {"Poland", "Slovakia", "Romania"}, "United Kingdom": {"Ireland"},
}


def check_symmetric() -> None:
    for a, bs in NEIGHBOURS.items():
        for b in bs:
            assert a in NEIGHBOURS.get(b, set()), (a, b)


def kinds_and_regime(rng: np.random.Generator) -> list[dict]:
    s15 = importlib.import_module("15_across_senders")
    s15.N_PERM = N_PERM
    d = pd.read_csv(PROC / "acts_all_senders.csv")
    d = d[d["usable"]].drop_duplicates("unit").reset_index(drop=True)
    d["dem_index"] = s15.regime(d)
    d["democracy"] = np.where(d["dem_index"].isna(), np.nan, (d["dem_index"] >= 0.5).astype(float))
    d["in_conflict"] = (d["conflict_context"].fillna("none") != "none").astype(float)
    for c in ("named_by_target", "outward_response", "arrests", "played_down"):
        d[c] = d[c].astype(float)
    d = d.rename(columns={"named_by_target": "named", "outward_response": "answered"})
    d["tier_C"] = (d["tier"] == "C").astype(float)
    d["fast"] = np.where(d["days_to_attribution"].notna(), (d["days_to_attribution"] <= 7).astype(float), np.nan)
    d["sender_setting"] = d["sender"] + "|" + d["in_conflict"].astype(int).astype(str)
    done = d[(d["tier"] != "D") & (d["foiled"].fillna("no") != "yes")]

    rows = []

    def add(check: str, label: str, frame: pd.DataFrame, x: str, y: str, strata: str) -> None:
        f = frame.dropna(subset=[x, y])
        obs, p = s15.perm_diff(f[x].to_numpy(float), f[y].to_numpy(float), f[strata].to_numpy(), rng)
        rows.append({"check": check, "test": label, "n": len(f), "if_yes": f.loc[f[x] == 1, y].mean(), "if_no": f.loc[f[x] == 0, y].mean(), "estimate": obs, "p": p})

    one = "1 without preparation and foiled plots"
    for y in ("named", "answered", "arrests"):
        add(one, f"{y}: interference (C) against violence or destruction (A, B)", done[done["tier"].isin(["A", "B", "C"])], "tier_C", y, "sender")
    for y in ("named", "answered", "arrests"):
        add(one, f"{y}: democratic against autocratic target", done, "democracy", y, "sender")
    nr = done[done["sender"] != "Russia"]
    add(one, "played down: democratic against autocratic target", nr, "democracy", "played_down", "sender")
    add(one, "named within a week (of those named with dates): democratic against autocratic target", done, "democracy", "fast", "sender")
    for y in ("answered", "named", "played_down"):
        add(one, f"{y}: inside an armed conflict against outside one", nr, "in_conflict", y, "sender")

    two = "2 target regime, label shuffled within sender and setting"
    for y in ("named", "answered", "arrests"):
        add(two, f"{y}: democratic against autocratic target", d, "democracy", y, "sender_setting")
    add(two, "played down: democratic against autocratic target", d[d["sender"] != "Russia"], "democracy", "played_down", "sender_setting")
    add(two, "named within a week (of those named with dates): democratic against autocratic target", d, "democracy", "fast", "sender_setting")
    return rows


def logit(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Newton steps; returns coefficients and ordinary standard errors (NaN coefficients if it does not settle)."""
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        H = (X * (p * (1 - p))[:, None]).T @ X
        try:
            stepv = np.linalg.solve(H, X.T @ (y - p))
        except np.linalg.LinAlgError:
            return np.full(len(b), np.nan), np.full(len(b), np.nan)
        b = b + stepv
        if np.abs(stepv).max() < 1e-9:
            return b, np.sqrt(np.diag(np.linalg.inv(H)))
    return np.full(len(b), np.nan), np.full(len(b), np.nan)


def targeting(rng: np.random.Generator) -> list[dict]:
    from scipy import stats
    s17 = importlib.import_module("17_partial_observability")
    d = s17.panel()
    ev = pd.read_csv(PROC / "leiden_events.csv").merge(pd.read_csv(PROC / "leiden_event_countries.csv"), on="event_id").rename(columns={"place": "country"})
    k = ev[ev["kinetic"].astype(bool)][["country", "year", "month"]].drop_duplicates().assign(violent=1)
    d = d.merge(k, how="left", on=["country", "year", "month"])
    d["violent"] = d["violent"].fillna(0).astype(int)
    names = ["size", "border", "aid"]
    X = np.column_stack([np.ones(len(d))] + [d[n].to_numpy(float) for n in names])
    blocks = {"whole months": pd.factorize(d["year"].astype(str) + "-" + d["month"].astype(str), sort=True)[0], "whole states": pd.factorize(d["country"], sort=True)[0]}
    rows = []
    for label, col in (("all operations", "hit"), ("violent or destructive operations", "violent")):
        y = d[col].to_numpy(float)
        b, se = logit(X, y)
        out = {n: {"check": "3 targeting, 31 states by 48 months", "test": f"{label}: logit coefficient of {n}", "n": len(d), "if_yes": y.mean(), "estimate": b[i + 1],
                   "p": 2 * stats.norm.sf(abs(b[i + 1] / se[i + 1]))} for i, n in enumerate(names)}
        for bl, ids in blocks.items():
            idx = [np.flatnonzero(ids == g) for g in range(ids.max() + 1)]
            draws = np.full((N_PERM, len(names)), np.nan)
            for r in range(N_PERM):
                pick = np.concatenate([idx[g] for g in rng.integers(0, len(idx), len(idx))])
                draws[r] = logit(X[pick], y[pick])[0][1:]
            ok = ~np.isnan(draws).any(1) & (np.abs(draws) < 20).all(1)
            for i, n in enumerate(names):
                v = draws[ok, i]
                out[n][f"p_resampling_{bl.replace(' ', '_')}"] = min(1.0, 2 * (1 + min((v <= 0).sum(), (v >= 0).sum())) / (len(v) + 1))
                out[n][f"draws_dropped_{bl.replace(' ', '_')}"] = int((~ok).sum())
        rows += list(out.values())
    return rows


def next_door(rng: np.random.Generator) -> list[dict]:
    s07 = importlib.import_module("07_answered")
    d = s07.load()
    sets = {"clean discrete": d["clean"] & d["discrete"], "all dated": d["dated"], "in scope, clean, discrete": d["in_scope"] & d["clean"] & d["discrete"]}
    rows = []
    for name, m in sets.items():
        s = d[m & ~d["duplicate"]].sort_values(["incident_date", "event_id"]).reset_index(drop=True)
        t, cs = s["incident_date"].to_numpy(), [set(c) for c in s["countries"]]
        near = [set().union(*[NEIGHBOURS.get(c, set()) for c in own]) - own for own in cs]
        days = (t[None, :] - t[:, None]) / np.timedelta64(1, "D")
        after = (days > 0) & (days <= s07.FOLLOW)
        same = np.array([[bool(cs[i] & cs[j]) for j in range(len(s))] for i in range(len(s))])
        nextd = np.array([[bool(near[i] & cs[j]) and not (cs[i] & cs[j]) for j in range(len(s))] for i in range(len(s))])
        keep = (s["incident_date"] <= s07.LAST_DAY - pd.Timedelta(days=s07.FOLLOW)).to_numpy()
        x = s["quick_arrest"].to_numpy(bool)[keep]
        strata = s["first_country"][keep]
        groups = [np.flatnonzero((strata == g).to_numpy()) for g in sorted(strata.unique())]
        for where, mat in (("same country (as published)", same), ("land neighbours", nextd), ("same country or land neighbours", same | nextd)):
            later = (after & mat).sum(1)[keep]
            obs = later[x].mean() - later[~x].mean()
            sims = np.empty(N_PERM)
            for b in range(N_PERM):
                xs = x.copy()
                for g in groups:
                    xs[g] = rng.permutation(x[g])
                sims[b] = later[xs].mean() - later[~xs].mean()
            rows.append({"check": "4 later acts within 180 days after an arrest within 30 days", "test": f"{name}: {where}", "n": int(keep.sum()), "if_yes": later[x].mean(),
                         "if_no": later[~x].mean(), "estimate": obs, "p": float((np.abs(sims - sims.mean()) >= abs(obs - sims.mean()) - 1e-12).mean())})
    return rows


def main() -> None:
    check_symmetric()
    rng = np.random.default_rng(2026)
    t = pd.DataFrame(kinds_and_regime(rng) + targeting(rng) + next_door(rng))
    t.to_csv(ART / "literature_checks.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 95)
    print(t.round(3).to_string(index=False))
    print("""
Caveats
- Coverage: the same provisional lists as steps 07, 15 and 17; dropping foiled plots and preparation leaves fewer acts, so a result
  that loses significance may only have lost its sample. Russian rows carry no 'foiled' field and are all kept.
- Coding: the neighbour list counts land borders only; the setting of Russian acts is taken as outside an armed conflict.
- Design: resampling 48 months or 31 states gives rough p-values; with 31 states the state version is the more cautious.
- Unobservable: an attacker who moves to a state that is not a land neighbour, or switches to another kind of act.""")


if __name__ == "__main__":
    main()
