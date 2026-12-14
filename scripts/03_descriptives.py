"""Descriptive views of the pair table:
  - pair counts by dyad and by year
  - dynamic distribution by dyad and by year
  - severity transition matrices (raw 0-6 grid + collapsed 3-bin grid)
  - initiator_change × dynamic crosstab

Two severity configurations:
  A) raw severity 0-6, note the bunching caveat
  B) coarse bins  {0-1: low, 2-4: mid, 5-6: high}; cross-bin transitions only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
ART = Path(__file__).resolve().parents[1] / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

BIN_EDGES = [-0.5, 1.5, 4.5, 10.5]
BIN_LABELS = ["low(0-1)", "mid(2-4)", "high(5-10)"]


def bin_severity(s: pd.Series) -> pd.Series:
    return pd.cut(s, bins=BIN_EDGES, labels=BIN_LABELS)


def header(title: str) -> None:
    print(f"\n{'='*8} {title} {'='*8}")


def main() -> None:
    p = pd.read_csv(PROC / "dcid_v2_pairs.csv", parse_dates=["start_t", "start_t1"])
    p["year_t"] = p["start_t"].dt.year
    p["sev_bin_t"] = bin_severity(p["severity_t"])
    p["sev_bin_t1"] = bin_severity(p["severity_t1"])

    # Coarse-bin dynamic: compare ordinal position of the two bins.
    bin_rank = {lbl: i for i, lbl in enumerate(BIN_LABELS)}
    rt = p["sev_bin_t"].astype(object).map(bin_rank).astype("Int64")
    rt1 = p["sev_bin_t1"].astype(object).map(bin_rank).astype("Int64")
    delta_bin = rt1 - rt
    p["dynamic_binned"] = np.where(
        delta_bin > 0, "escalation",
        np.where(delta_bin < 0, "de_escalation", "tit_for_tat"),
    )

    header("Pair count by dyad (all 29)")
    by_dyad = p.groupby(["dyad", "state_a", "state_b"]).size().rename("n_pairs").reset_index().sort_values("n_pairs", ascending=False)
    print(by_dyad.to_string(index=False))
    by_dyad.to_csv(ART / "pairs_by_dyad.csv", index=False)

    header("Pair count by year (year of incident_t)")
    by_year = p.groupby("year_t").size().rename("n_pairs")
    print(by_year.to_string())
    by_year.to_csv(ART / "pairs_by_year.csv")

    header("Severity transition matrix — raw severity (rows = sev_t, cols = sev_t+1)")
    tx_raw = pd.crosstab(p["severity_t"], p["severity_t1"], margins=True)
    print(tx_raw.to_string())
    tx_raw.to_csv(ART / "transition_matrix_raw.csv")

    header("Severity transition matrix — coarse bins")
    tx_bin = pd.crosstab(p["sev_bin_t"], p["sev_bin_t1"], margins=True)
    print(tx_bin.to_string())
    tx_bin.to_csv(ART / "transition_matrix_binned.csv")

    header("Dynamic distribution (strict raw severity, all pairs)")
    print(p["dynamic_strict"].value_counts().to_string())

    header("Dynamic distribution (binned severity, all pairs)")
    print(p["dynamic_binned"].value_counts().to_string())
    print(f"  n same-bin (tit_for_tat under binning): {(p['dynamic_binned']=='tit_for_tat').sum()} / {len(p)}")

    header("Dynamic × initiator_changed (raw strict)")
    known = p[p["initiator_change_known"]]
    print(pd.crosstab(known["initiator_changed"], known["dynamic_strict"]).to_string())

    header("Dynamic × initiator_changed (binned)")
    print(pd.crosstab(known["initiator_changed"], known["dynamic_binned"]).to_string())

    header("Top-6 dyads: dynamic_strict breakdown")
    top6 = by_dyad.head(6)["dyad"].astype(str).tolist()
    sub = p[p["dyad"].astype(str).isin(top6)]
    tab = pd.crosstab(sub["dyad"], sub["dynamic_strict"], normalize="index").round(3)
    cnts = pd.crosstab(sub["dyad"], sub["dynamic_strict"])
    print("counts:")
    print(cnts.to_string())
    print("row proportions:")
    print(tab.to_string())
    tab.to_csv(ART / "dynamic_by_top_dyad_strict.csv")

    header("Top-6 dyads: dynamic_binned breakdown")
    tab_b = pd.crosstab(sub["dyad"], sub["dynamic_binned"], normalize="index").round(3)
    cnts_b = pd.crosstab(sub["dyad"], sub["dynamic_binned"])
    print("counts:")
    print(cnts_b.to_string())
    print("row proportions:")
    print(tab_b.to_string())
    tab_b.to_csv(ART / "dynamic_by_top_dyad_binned.csv")

    header("Dynamic distribution by 4-year period (raw strict)")
    p["period"] = pd.cut(p["year_t"], bins=[1999, 2004, 2008, 2012, 2016, 2021],
                          labels=["2000-04", "2005-08", "2009-12", "2013-16", "2017-20"])
    print(pd.crosstab(p["period"], p["dynamic_strict"], normalize="index").round(3).to_string())

    # Persist the enriched pair table for the stats step.
    p.to_csv(PROC / "dcid_v2_pairs_enriched.csv", index=False)
    print(f"\nwrote {PROC / 'dcid_v2_pairs_enriched.csv'}")


if __name__ == "__main__":
    main()
