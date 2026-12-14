"""Build consecutive-incident-pair table per directed dyad.

Per user spec: emit *all* (incident_t, incident_t+1) pairs within each dyad,
and record both pair-type covariates so downstream analysis can slice either
way (initiator-change filter on/off; strict-vs-band severity dynamic).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"


def classify_dynamic(delta: float, band: int) -> str:
    if pd.isna(delta):
        return "unknown"
    if abs(delta) <= band:
        return "tit_for_tat"
    return "escalation" if delta > 0 else "de_escalation"


def main() -> None:
    df = pd.read_csv(PROC / "dcid_v2_normalized.csv", parse_dates=["start", "end"])
    df = df.dropna(subset=["start"]).sort_values(["dyad", "start", "incident_id"]).reset_index(drop=True)

    # Within each dyad, lag everything by one row to form (t, t+1) pairs.
    g = df.groupby("dyad", sort=False)
    nxt = g.shift(-1)

    pairs = pd.DataFrame({
        "dyad": df["dyad"],
        "state_a": df["state_a"],
        "state_b": df["state_b"],
        "id_t": df["incident_id"],
        "id_t1": nxt["incident_id"],
        "name_t": df["name"],
        "name_t1": nxt["name"],
        "start_t": df["start"],
        "start_t1": nxt["start"],
        "days_between": (nxt["start"] - df["start"]).dt.days,
        "method_t": df["method"],
        "method_t1": nxt["method"],
        "severity_t": df["severity"],
        "severity_t1": nxt["severity"],
        "initiator_side_t": df["initiator_side"],
        "initiator_side_t1": nxt["initiator_side"],
        "target_type_t": df["target_type"],
        "target_type_t1": nxt["target_type"],
        "objective_t": df["cyber_objective"],
        "objective_t1": nxt["cyber_objective"],
    })

    # Drop the last row of each dyad (no successor).
    pairs = pairs.dropna(subset=["id_t1"]).reset_index(drop=True)

    pairs["severity_delta"] = pairs["severity_t1"] - pairs["severity_t"]
    pairs["initiator_changed"] = (
        (pairs["initiator_side_t"] != pairs["initiator_side_t1"])
        & pairs["initiator_side_t"].isin(["A", "B"])
        & pairs["initiator_side_t1"].isin(["A", "B"])
    )
    pairs["initiator_change_known"] = (
        pairs["initiator_side_t"].isin(["A", "B"])
        & pairs["initiator_side_t1"].isin(["A", "B"])
    )

    pairs["dynamic_strict"] = pairs["severity_delta"].apply(lambda d: classify_dynamic(d, band=0))
    pairs["dynamic_band1"] = pairs["severity_delta"].apply(lambda d: classify_dynamic(d, band=1))

    out_path = PROC / "dcid_v2_pairs.csv"
    pairs.to_csv(out_path, index=False)
    print(f"wrote {out_path}")
    print(f"total pairs: {len(pairs)}")
    print(f"unique dyads with ≥1 pair: {pairs['dyad'].nunique()}")
    print("\npairs per dyad (top 10):")
    print(pairs.groupby("dyad").size().sort_values(ascending=False).head(10).to_string())

    print("\ndays_between summary:")
    print(pairs["days_between"].describe().to_string())

    print("\ninitiator-change distribution (where known):")
    known = pairs[pairs["initiator_change_known"]]
    print(known["initiator_changed"].value_counts(dropna=False).to_string())
    print(f"  (unknown: {(~pairs['initiator_change_known']).sum()} pairs dropped from this count)")

    print("\ndynamic_strict overall:")
    print(pairs["dynamic_strict"].value_counts(dropna=False).to_string())
    print("\ndynamic_band1 overall:")
    print(pairs["dynamic_band1"].value_counts(dropna=False).to_string())

    print("\ndynamic_strict among initiator-changed pairs only:")
    resp_only = known[known["initiator_changed"]]
    print(resp_only["dynamic_strict"].value_counts(dropna=False).to_string())
    print(f"  n = {len(resp_only)}")
    print("\ndynamic_band1 among initiator-changed pairs only:")
    print(resp_only["dynamic_band1"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
