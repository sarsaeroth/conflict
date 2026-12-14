"""Tests of the covert-signaling account (Carson and Yarhi-Milo 2017) on DCID pairs.

A covert signal has to be noticed by its target (intelligibility) and has to cost
or risk something (credibility). Coercive operations are built to be felt;
espionage is built to stay hidden. So:

  S1  coercive incidents draw a reply from the target more often than espionage
  S2  costlier incidents (severity >= 4) draw a reply more often than cheaper ones
  S3  replies to coercive incidents are themselves coercive more often than
      replies to espionage
  S4  coercive incidents win concessions more often than espionage
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from scipy import stats

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
ART = Path(__file__).resolve().parents[1] / "artifacts"
CAT = {1: "coercive", 4: "coercive", 2: "espionage", 3: "espionage"}


def two_by_two(label: str, group: pd.Series, outcome: pd.Series, names: tuple[str, str]) -> dict:
    ct = pd.crosstab(group, outcome)
    rate = ct[True] / ct.sum(axis=1)
    return {"test": label,
            "group_1": names[0], "n_1": int(ct.loc[names[0]].sum()), "rate_1": rate[names[0]],
            "group_2": names[1], "n_2": int(ct.loc[names[1]].sum()), "rate_2": rate[names[1]],
            "fisher_p": stats.fisher_exact(ct).pvalue}


def main() -> None:
    p = pd.read_csv(PROC / "dcid_v2_pairs_enriched.csv")
    p = p[p["initiator_change_known"]].copy()
    p["cat_t"], p["cat_t1"] = p["objective_t"].map(CAT), p["objective_t1"].map(CAT)
    p = p.dropna(subset=["cat_t", "cat_t1"])
    p["sev_t"] = p["severity_t"].ge(4).map({True: "severity 4+", False: "severity 0-3"})
    replies = p[p["initiator_changed"]]
    inc = pd.read_csv(PROC / "dcid_v2_normalized.csv")
    inc["cat"] = inc["cyber_objective"].map(CAT)
    inc = inc.dropna(subset=["cat"])

    rows = [
        two_by_two("S1 next incident is a reply by the target", p["cat_t"], p["initiator_changed"], ("coercive", "espionage")),
        two_by_two("S2 next incident is a reply by the target", p["sev_t"], p["initiator_changed"], ("severity 4+", "severity 0-3")),
        two_by_two("S3 the reply is coercive", replies["cat_t"], replies["cat_t1"] == "coercive", ("coercive", "espionage")),
        two_by_two("S4 incident won a concession", inc["cat"], inc["concession"] == 1, ("coercive", "espionage")),
    ]
    out = pd.DataFrame(rows)
    out.to_csv(ART / "covert_signaling_tests.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
