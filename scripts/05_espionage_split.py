"""Quick discrimination of espionage vs coercive cyber events in DCID v2.0.

Splits on cyber_objective (codebook III):
  espionage = {2, 3}
  coercive  = {1, 4}
Reports:
  - count and severity distribution per class
  - per-dyad share of espionage vs coercive
  - what the action-response pair analysis looks like when restricted to
    coercive-only (the more theoretically meaningful subset).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"

OBJ_LABEL = {1: "1.Disruption", 2: "2.Espion-short", 3: "3.Espion-long", 4: "4.Degrade"}


def header(title: str) -> None:
    print(f"\n{'='*8} {title} {'='*8}")


def classify_strict(delta: float) -> str:
    if pd.isna(delta):
        return "unknown"
    if delta == 0:
        return "tit_for_tat"
    return "escalation" if delta > 0 else "de_escalation"


def main() -> None:
    inc = pd.read_csv(PROC / "dcid_v2_normalized.csv", parse_dates=["start", "end"])
    inc["obj_label"] = inc["cyber_objective"].map(OBJ_LABEL)
    inc["category"] = np.where(inc["cyber_objective"].isin([2, 3]), "espionage",
                                np.where(inc["cyber_objective"].isin([1, 4]), "coercive", "unknown"))

    header("Cyber objective breakdown (incidents)")
    print(inc["obj_label"].value_counts(dropna=False).sort_index().to_string())
    print(f"\n  espionage: {(inc['category']=='espionage').sum()}")
    print(f"  coercive:  {(inc['category']=='coercive').sum()}")
    print(f"  unknown:   {(inc['category']=='unknown').sum()}")

    header("Severity distribution by category")
    print(pd.crosstab(inc["severity"], inc["category"], margins=True).to_string())

    header("Mean severity by objective")
    print(inc.groupby("obj_label")["severity"].agg(["mean", "median", "count"]).to_string())

    header("Top dyads — espionage vs coercive incident counts")
    by_d = inc.groupby(["dyad", "state_a", "state_b", "category"]).size().unstack(fill_value=0)
    by_d["total"] = by_d.sum(axis=1)
    by_d["espion_share"] = by_d.get("espionage", 0) / by_d["total"]
    print(by_d.sort_values("total", ascending=False).head(10).round(3).to_string())

    # Build coercive-only pair table to re-run the headline analysis.
    coercive = inc[inc["category"] == "coercive"].sort_values(["dyad", "start", "incident_id"]).reset_index(drop=True)
    g = coercive.groupby("dyad", sort=False)
    nxt = g.shift(-1)
    pairs = pd.DataFrame({
        "dyad": coercive["dyad"],
        "severity_t": coercive["severity"],
        "severity_t1": nxt["severity"],
        "obj_t": coercive["cyber_objective"],
        "obj_t1": nxt["cyber_objective"],
        "start_t": coercive["start"],
        "start_t1": nxt["start"],
    }).dropna(subset=["severity_t1"]).reset_index(drop=True)
    pairs["severity_delta"] = pairs["severity_t1"] - pairs["severity_t"]
    pairs["dynamic_strict"] = pairs["severity_delta"].apply(classify_strict)
    pairs["days_between"] = (pairs["start_t1"] - pairs["start_t"]).dt.days

    header("Coercive-only consecutive-pair analysis")
    print(f"n incidents (coercive): {len(coercive)}  →  n pairs: {len(pairs)}")
    print(f"unique dyads with ≥1 coercive pair: {pairs['dyad'].nunique()}")
    print("\ndynamic_strict on coercive-only pairs:")
    print(pairs["dynamic_strict"].value_counts().to_string())

    # Permutation null on coercive-only.
    rng = np.random.default_rng(2026)
    n_perm = 10_000
    by_dyad_idx = {d: g.index.to_numpy() for d, g in pairs.groupby("dyad", sort=False)}
    sev_t = pairs["severity_t"].to_numpy()
    sev_t1 = pairs["severity_t1"].to_numpy()

    null_tft, null_esc, null_dee = [], [], []
    for _ in range(n_perm):
        deltas = np.empty(len(pairs), dtype=float)
        for d, idx in by_dyad_idx.items():
            seq = np.concatenate([sev_t[idx], sev_t1[idx][-1:]])
            shuffled = rng.permutation(seq)
            deltas[idx] = shuffled[1:] - shuffled[:-1]
        cats = np.where(deltas > 0, "escalation",
                         np.where(deltas < 0, "de_escalation", "tit_for_tat"))
        n = len(cats)
        null_tft.append((cats == "tit_for_tat").sum() / n)
        null_esc.append((cats == "escalation").sum() / n)
        null_dee.append((cats == "de_escalation").sum() / n)

    obs_tft = (pairs["dynamic_strict"] == "tit_for_tat").mean()
    obs_esc = (pairs["dynamic_strict"] == "escalation").mean()
    obs_dee = (pairs["dynamic_strict"] == "de_escalation").mean()

    def two_sided(obs, null):
        a = np.asarray(null); c = a.mean()
        return float((np.abs(a - c) >= abs(obs - c)).mean())

    print(f"\nPermutation null (coercive-only, {n_perm} reps):")
    print(f"  TFT     observed {obs_tft:.3f}  null mean {np.mean(null_tft):.3f}  p={two_sided(obs_tft, null_tft):.4g}")
    print(f"  esc     observed {obs_esc:.3f}  null mean {np.mean(null_esc):.3f}  p={two_sided(obs_esc, null_esc):.4g}")
    print(f"  de-esc  observed {obs_dee:.3f}  null mean {np.mean(null_dee):.3f}  p={two_sided(obs_dee, null_dee):.4g}")

    header("Cross-category transitions (does espionage trigger coercion, etc.?)")
    seq = inc.sort_values(["dyad", "start", "incident_id"]).reset_index(drop=True)
    nxt = seq.groupby("dyad", sort=False).shift(-1)
    cat_pairs = pd.DataFrame({
        "from": seq["category"],
        "to": nxt["category"],
    }).dropna()
    print(pd.crosstab(cat_pairs["from"], cat_pairs["to"], margins=True).to_string())
    print("row proportions:")
    print(pd.crosstab(cat_pairs["from"], cat_pairs["to"], normalize="index").round(3).to_string())


if __name__ == "__main__":
    main()
