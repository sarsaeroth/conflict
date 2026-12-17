"""Drafting step 26: do states recruit foreigners to fight in place of drafting their own? Other states, 1950-2015 (design A in conflict-zdj.5.18).

A draft's presence comes from Mehrl and Escriba-Folch's file and is taken the year before. Drafts became rarer over time, so the year is held fixed.
"""
from __future__ import annotations

from importlib import import_module

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

step3 = import_module("03_who_recruits_foreigners")
ART = step3.ART
SIZE = ["ln_pop", "ln_gdp_pc"]


def table() -> pd.DataFrame:
    d, _ = step3.prepare()
    d = d.sort_values(["ccode", "year"]).reset_index(drop=True)
    g = d.groupby("ccode")
    follows = g.year.diff().eq(1)
    d["no_draft"] = (1 - g.draft_binary.shift()).where(follows)
    d["no_draft_x_war"] = d.no_draft * d.war
    ended = (g.draft_binary.shift().eq(1) & d.draft_binary.eq(0) & follows).astype(float)
    began = (g.draft_binary.shift().eq(0) & d.draft_binary.eq(1) & follows).astype(float)
    d["draft_ended_5y"] = ended.groupby(d.ccode).transform(lambda s: s.shift().rolling(5, min_periods=1).max())
    d["draft_ended"], d["draft_began"] = ended, began
    d["began_next_5y"] = began.groupby(d.ccode).transform(lambda s: s[::-1].shift().rolling(5, min_periods=1).max()[::-1])
    d["t"] = (d.year - 1985) / 10
    d["t2"] = d.t ** 2
    return d


def main() -> None:
    d = table()
    rows = []

    def run(claim: str, y: str, term: str, others: list[str], keep: pd.Series, clock: str | None) -> None:
        o = others + ["t", "t2"] + ([f"{clock}_t{k}" for k in (1, 2, 3)] if clock else [])
        s = d[keep].dropna(subset=[y, term, *o]).reset_index(drop=True)
        m = step3.base.logit(s, y, [term, *o])
        rows.append((claim, y, m.params[term], m.bse[term], m.pvalues[term], step3.flip(s, y, term, o), np.exp(m.params[term]),
                     np.exp(2.8 * m.bse[term]), int(m.nobs), s.ccode.nunique(), int(s[y].sum()), int(s.loc[s[term].ne(0), y].sum())))

    every = pd.Series(True, index=d.index)
    run("A1 at war: no draft, so foreign fighters", "new_fighters", "no_draft", ["democracy", *SIZE], d.war.eq(1), "new_fighters")
    run("A2 no draft matters more at war", "new_fighters", "no_draft_x_war", ["no_draft", "war", "democracy", *SIZE], every, "new_fighters")
    run("A3 foreign recruiting of any kind after a draft ends", "new_any", "draft_ended_5y", ["war", "democracy", *SIZE], every, "new_any")
    # A4: none of the states without a draft that started recruiting fighters brought one in, so a logit has no answer. An exact count replaces it
    k = d[d.draft_binary.eq(0)].dropna(subset=["began_next_5y", "new_fighters"])
    yes, no = k[k.new_fighters.eq(1)], k[k.new_fighters.eq(0)]
    p4 = binomtest(int(yes.began_next_5y.sum()), len(yes), no.began_next_5y.mean()).pvalue
    rows.append(("A4 foreign fighters, so no draft within five years (exact count)", "began_next_5y", np.nan, np.nan, p4, p4, np.nan, np.nan, len(k), k.ccode.nunique(), int(k.began_next_5y.sum()), int(yes.began_next_5y.sum())))
    print(f"A4: {len(yes)} starts, {int(yes.began_next_5y.sum())} followed by a draft; elsewhere {no.began_next_5y.mean():.1%} of years")
    r = pd.DataFrame(rows, columns=["claim", "outcome", "b", "se", "p_cluster", "p_flip", "odds_ratio", "smallest_detectable_odds_ratio", "n", "countries", "events", "events_with_term"])
    r["p_worse"] = r[["p_cluster", "p_flip"]].max(axis=1)
    r["p_holm"] = multipletests(r.p_worse, method="holm")[1]
    r.round(4).to_csv(ART / "draft_or_foreigners_tests.csv", index=False)
    print(r.round(3).T.to_string())

    # Added after the results were seen: what A1 rests on
    o = ["democracy", *SIZE, "t", "t2", *(f"new_fighters_t{j}" for j in (1, 2, 3))]
    s = d[d.war.eq(1)].dropna(subset=["new_fighters", "no_draft", *o]).reset_index(drop=True)
    checks = []

    def again(label: str, part: pd.DataFrame, controls: list[str]) -> None:
        part = part.reset_index(drop=True)
        m = step3.base.logit(part, "new_fighters", ["no_draft", *controls])
        checks.append((label, m.params["no_draft"], m.pvalues["no_draft"], step3.flip(part, "new_fighters", "no_draft", controls), len(part), int(part.new_fighters.sum())))

    again("as tested", s, o)
    again("wars at home only", s[s.war_home.eq(1)], o)
    again("large wars held fixed", s, [*o, "war_big"])
    again("1950 to 1989", s[s.year.lt(1990)], o)
    recruiters = s[s.new_fighters.eq(1)].ccode.value_counts()
    for c in recruiters.index[:4]:
        again(f"without {s.loc[s.ccode.eq(c), 'statenme'].iloc[0]}", s[s.ccode.ne(c)], o)
    c = pd.DataFrame(checks, columns=["check", "b", "p_cluster", "p_flip", "n", "starts"])
    c.round(4).to_csv(ART / "draft_or_foreigners_checks.csv", index=False)
    print(c.round(3).to_string(index=False))
    who = s[s.new_fighters.eq(1)][["statenme", "year", "no_draft", "war_home"]].sort_values(["no_draft", "statenme", "year"])
    who.to_csv(ART / "draft_or_foreigners_starts.csv", index=False)
    print(who.to_string(index=False))

    k = d.dropna(subset=["no_draft"])
    t = k.groupby(["war", "no_draft"]).agg(country_years=("year", "size"), fighters=("new_fighters", "sum"), open_door=("new_open_door", "sum"), any=("new_any", "sum")).reset_index()
    t["fighters_per_1000"] = (1000 * t.fighters / t.country_years).round(2)
    t.to_csv(ART / "draft_or_foreigners_rates.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
