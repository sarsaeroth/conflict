"""Re-run the P1 tests on an independent dataset: EuRepoC v1.3 (2000-2025).

Unit: a cyber incident with a state or state-affiliated initiator in one country
and a receiver in another. Severity is EuRepoC's weighted intensity.

  1. Matching against chance (H1/H2), replies vs continuations (H1a),
     coercive only (H3), and before/after 2021.
  2. Covert signaling (H5/H6) and disclosure: are incidents the attacker itself
     disclosed answered more often than incidents someone else uncovered?
  3. Cross-domain: are coercive incidents tied to an offline conflict more often
     than espionage?

"Noticed" operations (DDoS/defacement, wipers, ransomware, hijacking with
misuse, hack-and-leak) are treated as coercive; data theft and hijacking
without misuse as espionage.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw" / "eurepoc", ROOT / "data" / "processed", ROOT / "artifacts"
N_PERM = 10_000
KIND = {
    "Data theft": "espionage", "Hijacking without Misuse": "espionage",
    "DDoS/Defacement": "coercive", "Prolonged system outage (e.g., wiper)": "coercive",
    "Ransomware & data theft extortion": "coercive", "Hijacking with Misuse": "coercive",
    "Hack and leak": "coercive",
}


def load() -> pd.DataFrame:
    d = pd.read_csv(RAW / "eurepoc_dyadic_dataset_0_1.csv", low_memory=False)
    d = d[d["initiator_category"].isin(["State", "State affiliated actor"])]
    bad = {"Not available", "Unknown", "Not attributed"}
    d = d[d["initiator_alpha_2"].notna() & d["receiver_country_alpha_2_code"].notna()]
    d = d[~d["initiator_alpha_2"].isin(bad) & ~d["receiver_country_alpha_2_code"].isin(bad)]
    d = d[d["initiator_alpha_2"] != d["receiver_country_alpha_2_code"]]
    d = d.rename(columns={"initiator_alpha_2": "actor", "receiver_country_alpha_2_code": "target",
                          "weighted_intensity": "severity"})
    d["date"] = pd.to_datetime(d["start_date"], errors="coerce")
    d = d.dropna(subset=["date", "severity"]).drop_duplicates(["incident_id", "actor", "target"])
    d["dyad"] = [" - ".join(sorted(p)) for p in zip(d["actor"], d["target"])]
    d["side"] = np.where(d["actor"] < d["target"], "A", "B")
    d["kind"] = d["operation_type"].map(KIND)
    # 46% of start dates are 1 January: only the year is known.
    d["date_year_only"] = (d["date"].dt.month == 1) & (d["date"].dt.day == 1)
    d["offline"] = d["offline_conflict_intensity"].astype(str).str.startswith("Yes")
    d["responded"] = d["number_political_responses"].fillna(0) > 0
    disc = d["source_disclosure"].astype(str)
    d["disclosed_by"] = np.select(
        [disc.str.contains("attacker"), disc.str.contains("IT-security"), disc.str.contains("victim")],
        ["attacker", "security company", "victim or its government"], default="other")
    cols = ["incident_id", "name", "date", "dyad", "actor", "target", "side", "severity", "operation_type",
            "kind", "offline", "offline_conflict_name", "responded", "disclosed_by", "date_year_only"]
    return d[cols].sort_values(["dyad", "date", "incident_id"]).reset_index(drop=True)


def shares(df: pd.DataFrame) -> dict:
    sev, side, dy = df["severity"].to_numpy(), df["side"].to_numpy(), df["dyad"].to_numpy()
    same = dy[1:] == dy[:-1]
    delta, changed = (sev[1:] - sev[:-1])[same], (side[1:] != side[:-1])[same]
    out = {}
    for label, m in (("all pairs", np.ones_like(changed)), ("replies", changed), ("continuations", ~changed)):
        x = delta[m]
        out[label] = (len(x), (x == 0).mean() if len(x) else np.nan, (x > 0).mean() if len(x) else np.nan)
    return out


def matching(df: pd.DataFrame, sample: str, rng: np.random.Generator) -> list[dict]:
    df = df[df.groupby("dyad")["dyad"].transform("size") >= 2].reset_index(drop=True)
    obs = shares(df)
    groups = list(df.groupby(["dyad", "side"]).indices.values())
    sev = df["severity"].to_numpy()
    sims = {k: [] for k in obs}
    work = df.copy()
    for _ in range(N_PERM):
        s = sev.copy()
        for idx in groups:
            s[idx] = rng.permutation(s[idx])
        work["severity"] = s
        for k, v in shares(work).items():
            sims[k].append(v[1:])
    rows = []
    for k, (n, match, esc) in obs.items():
        v = np.asarray(sims[k])
        for j, (name, o) in enumerate((("matching", match), ("escalation", esc))):
            p = (np.sum(np.abs(v[:, j] - v[:, j].mean()) >= abs(o - v[:, j].mean())) + 1) / (N_PERM + 1)
            rows.append({"sample": sample, "pairs": k, "n_pairs": n, "dynamic": name,
                         "observed": o, "null": v[:, j].mean(), "p_two_sided": p})
    return rows


def rate_test(label: str, df: pd.DataFrame, group: str, outcome: str, a: str, b: str) -> dict:
    x, y = df[df[group] == a][outcome], df[df[group] == b][outcome]
    table = [[int(x.sum()), int((~x).sum())], [int(y.sum()), int((~y).sum())]]
    return {"test": label, "group_1": a, "n_1": len(x), "rate_1": x.mean(),
            "group_2": b, "n_2": len(y), "rate_2": y.mean(), "fisher_p": stats.fisher_exact(table).pvalue}


def main() -> None:
    d = load()
    d.to_csv(PROC / "eurepoc_incidents.csv", index=False)
    print(f"{d.incident_id.nunique()} incidents, {len(d)} incident-dyad rows, {d.dyad.nunique()} dyads, "
          f"{d.date.dt.year.min()}-{d.date.dt.year.max()}")
    print(d["kind"].value_counts(dropna=False).to_string())
    print(d["disclosed_by"].value_counts().to_string())

    rng = np.random.default_rng(2026)
    rows = []
    rows += matching(d, "all incidents", rng)
    rows += matching(d[d["kind"] == "coercive"], "coercive only", rng)
    rows += matching(d[d["kind"] == "espionage"], "espionage only", rng)
    rows += matching(d[d["date"].dt.year <= 2020], "2000-2020", rng)
    rows += matching(d[d["date"].dt.year >= 2021], "2021-2025", rng)
    m = pd.DataFrame(rows)
    m.to_csv(ART / "eurepoc_matching.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n", m.round(4).to_string(index=False))

    # next incident in the dyad is launched by the other side
    d["next_is_reply"] = (d["side"] != d.groupby("dyad")["side"].shift(-1))
    has_next = d.groupby("dyad").cumcount(ascending=False) > 0
    p = d[has_next].copy()
    p["sev"] = np.where(p["severity"] >= 3, "intensity 3+", "intensity 0-2")
    k = d.dropna(subset=["kind"])
    nru = k[k["dyad"] != "RU - UA"]
    tests = [
        rate_test("H5 next incident is a reply by the target", p, "kind", "next_is_reply", "coercive", "espionage"),
        rate_test("H6 next incident is a reply by the target", p, "sev", "next_is_reply", "intensity 3+", "intensity 0-2"),
        rate_test("victim made a political response", k, "kind", "responded", "coercive", "espionage"),
        rate_test("disclosure: next incident is a reply by the target", p, "disclosed_by", "next_is_reply", "attacker", "security company"),
        rate_test("disclosure: victim made a political response", d, "disclosed_by", "responded", "attacker", "security company"),
        rate_test("disclosure: victim made a political response", d, "disclosed_by", "responded", "victim or its government", "security company"),
        rate_test("cross-domain: tied to an offline conflict", k, "kind", "offline", "coercive", "espionage"),
        rate_test("cross-domain: tied to an offline conflict, excluding Russia-Ukraine", nru, "kind", "offline", "coercive", "espionage"),
    ]
    t = pd.DataFrame(tests)
    t.to_csv(ART / "eurepoc_tests.csv", index=False)
    print("\n", t.round(4).to_string(index=False))
    print("\ndisclosure by kind of operation:")
    print(pd.crosstab(k["disclosed_by"], k["kind"]).to_string())


if __name__ == "__main__":
    main()
