"""Time between incidents, in DCID and EuRepoC.

1. Gaps between consecutive incidents in a dyad: replies vs continuations,
   coercive vs espionage.
2. Severity matching by gap length. If matching is concentrated in incidents
   that start within days of each other, it is more likely one campaign recorded
   several times than one incident answering another. Null: shuffle severities
   within dyad x side x era (dates stay put, so gap bands are fixed).
3. Burstiness per dyad: B = (sd - mean) / (sd + mean) of the gaps. B is 0 for
   random (Poisson) timing, positive for bursts, negative for regular spacing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC, ART = ROOT / "data" / "processed", ROOT / "artifacts"
N_PERM = 10_000
CAT = {1: "coercive", 4: "coercive", 2: "espionage", 3: "espionage"}
BANDS = [(-1, 0, "same day"), (0, 30, "1-30 days"), (30, 180, "31-180 days"), (180, 10**6, "over 180 days"),
         (30, 10**6, "all over 30 days")]


def load() -> dict[str, pd.DataFrame]:
    d = pd.read_csv(PROC / "dcid_v2_normalized.csv", parse_dates=["start"])
    d = d[d["initiator_side"].isin(["A", "B"])].dropna(subset=["severity", "start"])
    d = d.rename(columns={"initiator_side": "side", "start": "date"})
    d["kind"] = d["cyber_objective"].map(CAT)
    d["era"] = pd.cut(d["date"].dt.year, [1999, 2008, 2012, 2016, 2022]).astype(str)
    e = pd.read_csv(PROC / "eurepoc_incidents.csv", parse_dates=["date"])
    e["era"] = pd.cut(e["date"].dt.year, [1999, 2014, 2018, 2021, 2026]).astype(str)
    out = {}
    for name, df in (("DCID", d), ("EuRepoC", e)):
        df = df[df.groupby("dyad")["dyad"].transform("size") >= 2]
        out[name] = df.sort_values(["dyad", "date", "incident_id"]).reset_index(drop=True)
    return out


def main() -> None:
    data = load()
    rng = np.random.default_rng(2026)
    gap_rows, match_rows, burst_rows = [], [], []
    for name, df in data.items():
        dy, sev = df["dyad"].to_numpy(), df["severity"].to_numpy()
        same = dy[1:] == dy[:-1]
        gap = (df["date"].to_numpy()[1:] - df["date"].to_numpy()[:-1]).astype("timedelta64[D]").astype(int)[same]
        reply = (df["side"].to_numpy()[1:] != df["side"].to_numpy()[:-1])[same]
        kind = df["kind"].to_numpy()[1:][same]

        for label, mask in (("all", np.ones_like(reply)), ("replies", reply), ("continuations", ~reply),
                            ("coercive", kind == "coercive"), ("espionage", kind == "espionage")):
            g = gap[mask]
            gap_rows.append({"dataset": name, "pairs": label, "n": len(g), "median_days": np.median(g),
                             "p25": np.percentile(g, 25), "p75": np.percentile(g, 75),
                             "same_day": (g == 0).mean(), "within_30_days": (g <= 30).mean()})
        for a, b in (("replies", "continuations"), ("coercive", "espionage")):
            m = {"replies": reply, "continuations": ~reply, "coercive": kind == "coercive", "espionage": kind == "espionage"}
            gap_rows.append({"dataset": name, "pairs": f"{a} vs {b} (Mann-Whitney p)", "n": len(gap),
                             "median_days": stats.mannwhitneyu(gap[m[a]], gap[m[b]]).pvalue})

        groups = list(df.groupby(["dyad", "side", "era"]).indices.values())
        obs = {lab: ((sev[1:] - sev[:-1])[same][(gap > lo) & (gap <= hi)] == 0) for lo, hi, lab in BANDS}
        sims = {lab: np.empty(N_PERM) for _, _, lab in BANDS}
        for i in range(N_PERM):
            s = sev.copy()
            for idx in groups:
                s[idx] = rng.permutation(s[idx])
            eq = (s[1:] - s[:-1])[same] == 0
            for lo, hi, lab in BANDS:
                sims[lab][i] = eq[(gap > lo) & (gap <= hi)].mean()
        for _, _, lab in BANDS:
            o, v = obs[lab].mean(), sims[lab]
            match_rows.append({"dataset": name, "gap": lab, "n_pairs": len(obs[lab]), "matching": o, "null": v.mean(),
                               "p_one_sided": (np.sum(v >= o) + 1) / (N_PERM + 1)})

        g = pd.DataFrame({"dyad": dy[1:][same], "gap": gap}).groupby("dyad")["gap"].agg(["count", "mean", "std"])
        g = g[g["count"] >= 10]
        g["burstiness"] = (g["std"] - g["mean"]) / (g["std"] + g["mean"])
        burst_rows.append(g.assign(dataset=name).reset_index().rename(columns={"count": "n_gaps", "mean": "mean_gap_days"})
                          [["dataset", "dyad", "n_gaps", "mean_gap_days", "burstiness"]])

    pd.set_option("display.width", 200)
    gaps = pd.DataFrame(gap_rows)
    gaps.to_csv(ART / "timing_gaps.csv", index=False)
    print(gaps.round(3).to_string(index=False))
    match = pd.DataFrame(match_rows)
    match.to_csv(ART / "timing_matching_by_gap.csv", index=False)
    print("\n", match.round(4).to_string(index=False))
    burst = pd.concat(burst_rows).sort_values(["dataset", "burstiness"], ascending=[True, False])
    burst.to_csv(ART / "timing_burstiness.csv", index=False)
    print("\n", burst.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
