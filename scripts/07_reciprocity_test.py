"""Is severity matching reciprocal, or is it each side repeating itself?

The headline permutation test (04_stats.py) shuffles severities within a dyad.
If the two sides of a dyad have different habitual severities, a run of
same-initiator incidents matches itself and inflates "tit-for-tat" without any
reply taking place. This script separates the two:

  response pairs      -- incident t+1 launched by the target of incident t
  continuation pairs  -- incident t+1 launched by the same side as incident t

and tests each against a stricter null that shuffles severities within
dyad x initiator side, preserving each side's own severity distribution.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
ART = Path(__file__).resolve().parents[1] / "artifacts"
N_PERM = 10_000
KINDS = ["tit_for_tat", "escalation", "de_escalation"]


def pair_stats(df: pd.DataFrame) -> dict[tuple[str, str], float]:
    """Shares of each dynamic among response and continuation pairs."""
    sev = df["severity"].to_numpy()
    side = df["initiator_side"].to_numpy()
    dyad = df["dyad"].to_numpy()
    same_dyad = dyad[1:] == dyad[:-1]
    delta = (sev[1:] - sev[:-1])[same_dyad]
    changed = (side[1:] != side[:-1])[same_dyad]
    out = {}
    for label, mask in (("response", changed), ("continuation", ~changed)):
        d = delta[mask]
        out[(label, "n")] = len(d)
        out[(label, "tit_for_tat")] = (d == 0).mean()
        out[(label, "escalation")] = (d > 0).mean()
        out[(label, "de_escalation")] = (d < 0).mean()
    return out


def main() -> None:
    df = pd.read_csv(PROC / "dcid_v2_normalized.csv", parse_dates=["start"])
    df = df[df["initiator_side"].isin(["A", "B"])].dropna(subset=["severity", "start"])
    df = df.sort_values(["dyad", "start", "incident_id"]).reset_index(drop=True)
    obs = pair_stats(df)

    rows = []
    # Four eras of roughly equal incident counts. Shuffling only within an era
    # removes matching that comes from a dyad's severity level drifting over time.
    df["era"] = pd.cut(df["start"].dt.year, [1999, 2008, 2012, 2016, 2022]).astype(str)
    for null_name, keys in (("within dyad", ["dyad"]), ("within dyad x side", ["dyad", "initiator_side"]),
                            ("within dyad x side x era", ["dyad", "initiator_side", "era"])):
        rng = np.random.default_rng(2026)
        groups = list(df.groupby(keys).indices.values())
        sims = {k: [] for k in obs if k[1] != "n"}
        work = df.copy()
        sev = df["severity"].to_numpy().copy()
        for _ in range(N_PERM):
            s = sev.copy()
            for idx in groups:
                s[idx] = rng.permutation(s[idx])
            work["severity"] = s
            st = pair_stats(work)
            for k in sims:
                sims[k].append(st[k])
        for (label, kind), vals in sims.items():
            vals = np.asarray(vals)
            o = obs[(label, kind)]
            p = (np.sum(np.abs(vals - vals.mean()) >= abs(o - vals.mean())) + 1) / (N_PERM + 1)
            rows.append({"pair_type": label, "n_pairs": obs[(label, "n")], "dynamic": kind, "null": null_name,
                         "observed": o, "null_mean": vals.mean(), "p_two_sided": p})
    out = pd.DataFrame(rows).sort_values(["null", "pair_type", "dynamic"])
    out.to_csv(ART / "reciprocity_test.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
