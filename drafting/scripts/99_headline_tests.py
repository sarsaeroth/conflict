"""Drafting step 99: one test per claim, corrected together (Benjamini-Hochberg). Where a claim has several nulls, the largest p counts."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

ART = Path(__file__).resolve().parents[1] / "artifacts"


def main() -> None:
    rows = []
    r = pd.read_csv(ART / "recruit_tests.csv")
    for c in r[r.outcome.eq("fighters") & ~r.claim.str.contains("added after")].itertuples():
        rows.append((f"foreign fighters: {c.claim}", c.b, max(x for x in (c.p_cluster, c.p_flip, c.p_swap) if pd.notna(x))))
    for c in pd.read_csv(ART / "company_tests.csv").itertuples():
        if "without the United States" not in c.claim:
            rows.append((f"companies, {c.claim}", c.b, max(x for x in (c.p_cluster, c.p_flip, c.p_swap) if pd.notna(x))))
    for c in pd.read_csv(ART / "wagner_tests.csv").itertuples():
        rows.append((f"Wagner, {c.test}", c.hosts - c.others, c.p))
    n = pd.read_csv(ART / "neighbourhood_tests.csv")
    # Holding the neighbourhood fixed re-tests the democracy claim: it enters once, with its largest p. Extra rows would loosen the correction for the rest
    again = n[n.kind.isin(["A1", "A2"])]
    rows = [(c, b, max(p, again[["p_cluster", "p_flip"]].max(axis=None))) if c == "foreign fighters: democracy" else (c, b, p) for c, b, p in rows]
    t = n[n.kind.eq("A3")].iloc[0]
    rows.append((f"foreign fighters: {t.claim}", t.b, max(t.p_cluster, t.p_flip)))
    k = pd.read_csv(ART / "neighbourhood_break.csv").iloc[0]
    rows.append((f"foreign fighters: {k.what}", k.z_or_b, k.p))
    t = pd.DataFrame(rows, columns=["claim", "effect", "p"])
    t["p_adjusted"] = multipletests(t.p, method="fdr_bh")[1]
    t["survives"] = t.p_adjusted < .05
    t.sort_values("p").round(4).to_csv(ART / "headline_tests_adjusted.csv", index=False)
    print(t.sort_values("p").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
