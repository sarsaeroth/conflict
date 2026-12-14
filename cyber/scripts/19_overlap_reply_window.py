"""How independent is the EuRepoC replication, and does the reply result depend on how a
reply is defined?

1. Overlap. For each DCID campaign, is there a EuRepoC incident with the same attacker and
   victim starting in the same or an adjacent year (loose), or within 31 days (tight)?
   Names differ too much between the datasets to match on. Loose overstates the overlap
   and tight understates it.
2. EuRepoC after DCID ends. DCID stops at the end of 2020, so EuRepoC incidents from 2021
   on cannot be the same records. The headline EuRepoC tests are repeated on them.
3. Reply within a fixed window. The main test asks whether the *next* incident in the dyad
   comes from the other side. Here: does the target start an operation against the
   attacker within 180 or 365 days? Incidents too close to the end of the data to observe
   the whole window are left out. EuRepoC uses precisely dated incidents only.

Reads data/processed/dcid_campaigns.csv and eurepoc_incidents.csv.
Writes artifacts/dataset_overlap.csv, eurepoc_after_dcid.csv, reply_within_window.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable

ROOT = Path(__file__).resolve().parents[1]
PROC, ART = ROOT / "data" / "processed", ROOT / "artifacts"
CAT = {1: "coercive", 4: "coercive", 2: "espionage", 3: "espionage"}
ISO = {"Afghanistan": "AF", "Australia": "AU", "Bahrain": "BH", "Canada": "CA", "China": "CN", "Estonia": "EE",
       "France": "FR", "Georgia": "GE", "Germany": "DE", "India": "IN", "Iran": "IR", "Iraq": "IQ", "Israel": "IL",
       "Japan": "JP", "Lebanon": "LB", "Lithuania": "LT", "N Korea": "KP", "Pakistan": "PK", "Philippines": "PH",
       "Poland": "PL", "Russia": "RU", "S Korea": "KR", "Saudi Arabia": "SA", "Singapore": "SG", "Syria": "SY",
       "Taiwan": "TW", "Turkey": "TR", "UK": "GB", "US": "US", "Ukraine": "UA", "Vietnam": "VN"}
WINDOWS = (180, 365)


def dcid() -> pd.DataFrame:
    d = pd.read_csv(PROC / "dcid_campaigns.csv", parse_dates=["start"])
    d = d[d["initiator_side"].isin(["A", "B"])].dropna(subset=["start"]).rename(columns={"start": "date"})
    a, b = d["state_a"].map(ISO), d["state_b"].map(ISO)
    d["actor"] = np.where(d["initiator_side"] == "A", a, b)
    d["target"] = np.where(d["initiator_side"] == "A", b, a)
    d["dyad"] = d["dyad"].astype(str)
    d["kind"] = d["cyber_objective"].map(CAT)
    return d


def eurepoc() -> pd.DataFrame:
    return pd.read_csv(PROC / "eurepoc_incidents.csv", parse_dates=["date"])


def overlap(d: pd.DataFrame, e: pd.DataFrame) -> pd.DataFrame:
    by = {k: g for k, g in e.groupby(["actor", "target"])}
    loose, tight = [], []
    for r in d.itertuples():
        g = by.get((r.actor, r.target))
        if g is None:
            loose.append(False), tight.append(False)
            continue
        loose.append(bool((abs(g["date"].dt.year - r.date.year) <= 1).any()))
        precise = g[~g["date_year_only"]]
        tight.append(bool((abs((precise["date"] - r.date).dt.days) <= 31).any()))
    d = d.assign(loose=loose, tight=tight)
    d = d[d["date"].dt.year >= e["date"].dt.year.min()]
    rows = [{"dcid_campaigns": "all", "n": len(d), "loose_match": d["loose"].mean(), "tight_match": d["tight"].mean()}]
    for k, g in d.groupby("kind"):
        rows.append({"dcid_campaigns": k, "n": len(g), "loose_match": g["loose"].mean(), "tight_match": g["tight"].mean()})
    return pd.DataFrame(rows)


def fisher(test: str, sample: str, df: pd.DataFrame, outcome: str) -> dict:
    x, y = (df[df["kind"] == k][outcome].astype(bool) for k in ("coercive", "espionage"))
    t = [[int(x.sum()), int((~x).sum())], [int(y.sum()), int((~y).sum())]]
    return {"test": test, "sample": sample, "n_coercive": len(x), "rate_coercive": x.mean(), "n_espionage": len(y),
            "rate_espionage": y.mean(), "p": stats.fisher_exact(t).pvalue}


def within_dyad(df: pd.DataFrame, outcome: str) -> tuple[float, float]:
    tables = []
    for _, g in df[df["kind"].isin(["coercive", "espionage"])].groupby("dyad"):
        t = pd.crosstab(g["kind"] == "coercive", g[outcome].astype(bool)).reindex(
            index=[True, False], columns=[True, False], fill_value=0)
        if t.sum(axis=1).min() > 0:
            tables.append(t.to_numpy())
    st = StratifiedTable(tables)
    return st.oddsratio_pooled, st.test_null_odds().pvalue


def next_reply(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["dyad", "date", "incident_id"]).reset_index(drop=True)
    df["next_is_reply"] = df["side"] != df.groupby("dyad")["side"].shift(-1)
    return df[df.groupby("dyad").cumcount(ascending=False) > 0]


def after_dcid(e: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, s in (("2003-2020", e[e["date"].dt.year <= 2020]), ("2021 on", e[e["date"].dt.year >= 2021])):
        inc = s.drop_duplicates("incident_id")
        rows.append(fisher("political response", label, inc, "responded"))
        rows.append(fisher("tied to offline conflict", label, inc, "offline"))
        rows.append(fisher("next incident is a reply (precise dates)", label, next_reply(s[~s["date_year_only"]]), "next_is_reply"))
    return pd.DataFrame(rows)


def reply_window(df: pd.DataFrame, dataset: str) -> list[dict]:
    end = df["date"].max()
    starts = {k: np.sort(g["date"].to_numpy()) for k, g in df.groupby(["actor", "target"])}
    rows = []
    for w in WINDOWS:
        d = df[df["date"] <= end - pd.Timedelta(days=w)].copy()
        hit = []
        for r in d.itertuples():
            f = starts.get((r.target, r.actor))
            lo, hi = np.datetime64(r.date), np.datetime64(r.date + pd.Timedelta(days=w))
            hit.append(f is not None and bool(np.searchsorted(f, hi, "right") - np.searchsorted(f, lo, "right") > 0))
        d["reply"] = hit
        row = fisher(f"target starts an operation within {w} days", dataset, d, "reply")
        row["within_dyad_odds_ratio"], row["within_dyad_p"] = within_dyad(d, "reply")
        rows.append(row)
    return rows


def main() -> None:
    d, e = dcid(), eurepoc()
    ov = overlap(d, e)
    ov.to_csv(ART / "dataset_overlap.csv", index=False)
    print(ov.round(3).to_string(index=False))
    ad = after_dcid(e)
    ad.to_csv(ART / "eurepoc_after_dcid.csv", index=False)
    print(ad.round(4).to_string(index=False))
    rw = pd.DataFrame(reply_window(d, "DCID campaigns") + reply_window(e[~e["date_year_only"]], "EuRepoC precise dates"))
    rw.to_csv(ART / "reply_within_window.csv", index=False)
    print(rw.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
