"""Drafting step 07: do the results depend on who sorted the policies by kind?

Coder A is the first coder (kinds.csv). Coders B and C (second_coding.csv) worked blind to A's codes, the question and the results. B saw what A
saw; C saw only the description and the skill flag, not the state, the years or whether the state was at war, because a coder who knows of a war
may call a policy 'war' for that reason. Plan fixed in conflict-zdj.5.22 before the second codes were seen: a claim stands if it keeps its sign
and both p values stay under 0.05 in every version. Personal rule was not in the plan.
"""
from __future__ import annotations

from importlib import import_module
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
CODES, ART = HERE / "data" / "raw" / "handcoded_policies", HERE / "artifacts"
base, three = import_module("02_replicate"), import_module("03_who_recruits_foreigners")
KINDS = ["war", "guard", "specialist", "standing", "open_door"]
FIGHT = ["war", "guard"]


def kappa(a: pd.Series, b: pd.Series) -> float:
    chance = sum(a.eq(k).mean() * b.eq(k).mean() for k in set(a) | set(b))
    return (a.eq(b).mean() - chance) / (1 - chance)


def agreement(w: pd.DataFrame) -> pd.DataFrame:
    rng, rows = np.random.default_rng(2026), []
    for x, y in combinations("ABC", 2):
        for what, t in (("five kinds", w), ("fighters, yes or no", w.isin(FIGHT))):
            draws = [kappa(s[x], s[y]) for s in (t.iloc[rng.integers(0, len(t), len(t))] for _ in range(2000))]
            rows.append((x + y, what, len(t), t[x].eq(t[y]).mean(), kappa(t[x], t[y]), *np.quantile(draws, [.025, .975])))
    return pd.DataFrame(rows, columns=["coders", "what", "policies", "share_agreed", "kappa", "low", "high"])


def versions(w: pd.DataFrame) -> dict[str, pd.Series]:
    """The pooled versions keep A's kind unless it is on the wrong side of fighters, yes or no; then 'war' or 'standing'. Only that split is used here."""
    votes = w.isin(FIGHT).sum(axis=1)
    pooled = {"majority of three": votes.ge(2), "widest: any coder": votes.ge(1), "narrowest: all coders": votes.eq(3)}
    return {f"coder {c}": w[c] for c in "ABC"} | {k: w.A.where(w.A.isin(FIGHT).eq(v), v.map({True: "war", False: "standing"})) for k, v in pooled.items()}


def main() -> None:
    s = pd.read_csv(CODES / "second_coding.csv").pivot(index="obs", columns="coder", values="kind")
    w = pd.read_csv(CODES / "kinds.csv").set_index("obs").kind.rename("A").to_frame().join(s, validate="one_to_one")
    assert w.isin(KINDS).all(axis=None) and len(w) == 114
    a = agreement(w)
    a.round(3).to_csv(ART / "coding_agreement.csv", index=False)
    print(a.round(3).to_string(index=False))
    print(pd.crosstab(w.A, w.B), pd.crosstab(w.A, w.C), sep="\n")

    rows, size = [], ["ln_pop", "ln_gdp_pc"]
    for name, kind in versions(w).items():
        d, _ = three.prepare(kind.rename("kind").reset_index())
        for claim, term, others in (("democracy", "democracy", ["war", *size]), ("being at war", "war", ["democracy", *size]),
                                    ("personal rule, among dictatorships (not in the plan)", "personalism", ["war", *size])):
            o, y = [*others, *(f"new_fighters_t{k}" for k in (1, 2, 3))], "new_fighters"
            q = d.dropna(subset=[y, term, *o]).reset_index(drop=True)
            m = base.logit(q, y, [term, *o])
            swap = three.swap(q, y, term, o) if term == "democracy" else np.nan
            rows.append((claim, name, m.params[term], m.bse[term], m.pvalues[term], three.flip(q, y, term, o), swap, int(q[y].sum()), int(q.loc[q.v2x_polyarchy.gt(.5), y].sum()), len(q)))
    t = pd.DataFrame(rows, columns=["claim", "coding", "b", "se", "p_cluster", "p_flip", "p_swap", "starts", "starts_in_democracies", "n"]).sort_values("claim", kind="stable")
    t.round(4).to_csv(ART / "coding_retests.csv", index=False)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
