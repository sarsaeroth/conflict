"""Who gets targeted: defense industry, military, civilian government, others.

DCID: target type (private / government non-military / government military)
crossed with the critical-infrastructure sector (6 = defense industrial base).
EuRepoC: receiver subcategories ('Defence industry', 'Military',
'Government / ministries').

1. Profile of each target group: espionage share, severity, supply-chain use,
   concessions or political responses, link to an offline conflict.
2. Is each group answered? Share of incidents followed within a year by an
   incident from the target against the attacker.
3. Time to reply: Cox model stratified by dyad, with kind of operation,
   severity and target group.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "artifacts"
CAT = {1: "coercive", 4: "coercive", 2: "espionage", 3: "espionage"}
ORDER = ["defense industry", "military", "civilian government", "other"]


def load_dcid() -> pd.DataFrame:
    d = pd.read_csv(PROC / "dcid_v2_normalized.csv", parse_dates=["start"])
    d = d[d["initiator_side"].isin(["A", "B"])].rename(columns={"initiator_side": "side", "start": "date"})
    d["kind"] = d["cyber_objective"].map(CAT)
    # Sector 6 holds contractors and military networks alike; the military ones go with "military".
    d["group"] = np.select([(d["crit_inf"] == 6) & (d["target_type"] == 1), d["target_type"] == 3, d["target_type"] == 2],
                           ["defense industry", "military", "civilian government"], "other")
    d["good_outcome"] = d["concession"] == 1          # attacker won a concession
    d["offline"] = np.nan
    d["supply_chain"] = d["supply_chain"] == 1
    return d[["incident_id", "dyad", "date", "side", "severity", "kind", "group", "good_outcome", "offline", "supply_chain"]]


def load_eurepoc() -> pd.DataFrame:
    e = pd.read_csv(PROC / "eurepoc_incidents.csv", parse_dates=["date"])
    raw = pd.read_csv(RAW / "eurepoc" / "eurepoc_dyadic_dataset_0_1.csv", low_memory=False)
    raw = raw.rename(columns={"initiator_alpha_2": "actor", "receiver_country_alpha_2_code": "target"})
    sub = raw.groupby(["incident_id", "actor", "target"])["receiver_subcategory"].agg(lambda s: " | ".join(map(str, s)))
    e = e.join(sub, on=["incident_id", "actor", "target"])
    s = e["receiver_subcategory"].fillna("")
    dib, mil, gov = s.str.contains("Defence industry"), s.str.contains("Military"), s.str.contains("Government / ministries")
    # An incident hitting both contractors and the armed forces counts as military.
    e["group"] = np.select([dib & ~mil, mil, gov], ["defense industry", "military", "civilian government"], "other")
    e["good_outcome"] = e["responded"]                  # victim made a political response
    e["supply_chain"] = np.nan
    return e[["incident_id", "dyad", "date", "side", "severity", "kind", "group", "good_outcome", "offline", "supply_chain"]]


def add_reply_time(df: pd.DataFrame) -> pd.DataFrame:
    """Days until the target next acts against the attacker; censored at the end of the data."""
    df = df.sort_values(["dyad", "date", "incident_id"]).reset_index(drop=True)
    end = df["date"].max()
    days, event = [], []
    for _, g in df.groupby("dyad", sort=False):
        t, side = g["date"].to_numpy(), g["side"].to_numpy()
        for i in range(len(g)):
            later = np.where((side[i + 1:] != side[i]))[0]
            if len(later):
                days.append((t[i + 1 + later[0]] - t[i]) / np.timedelta64(1, "D")); event.append(1)
            else:
                days.append((end.to_datetime64() - t[i]) / np.timedelta64(1, "D")); event.append(0)
    df["reply_days"], df["replied"] = np.maximum(np.array(days), 0.5), event
    df["reply_within_year"] = (df["replied"] == 1) & (df["reply_days"] <= 365)
    df["observed_year"] = (end - df["date"]).dt.days >= 365   # a full year of follow-up exists
    return df


def main() -> None:
    pd.set_option("display.width", 220)
    prof, tests, cox = [], [], []
    for name, df in (("DCID", load_dcid()), ("EuRepoC", load_eurepoc())):
        df = add_reply_time(df.dropna(subset=["kind"]))
        full = df[df["observed_year"]]
        for g in ORDER:
            x, xf = df[df["group"] == g], full[full["group"] == g]
            prof.append({"dataset": name, "target": g, "n": len(x), "espionage": (x["kind"] == "espionage").mean(),
                         "mean_severity": x["severity"].mean(), "supply_chain": x["supply_chain"].mean(),
                         "concession_or_political_response": x["good_outcome"].mean(), "offline_conflict": x["offline"].mean(),
                         "reply_within_year": xf["reply_within_year"].mean()})
        for outcome, frame in (("espionage", df.assign(espionage=df["kind"] == "espionage")), ("reply_within_year", full),
                               ("good_outcome", df)):
            for other in ("military", "civilian government"):
                a, b = frame[frame["group"] == "defense industry"][outcome], frame[frame["group"] == other][outcome]
                tests.append({"dataset": name, "outcome": outcome, "defense_industry": a.mean(), "n_1": len(a),
                              "compared_with": other, "rate": b.mean(), "n_2": len(b),
                              "fisher_p": stats.fisher_exact([[int(a.sum()), int((~a).sum())], [int(b.sum()), int((~b).sum())]]).pvalue})
        X = pd.DataFrame({"coercive": (df["kind"] == "coercive").astype(float),
                          "severity": df["severity"].astype(float)})
        for g in ORDER[:3]:
            X[g] = (df["group"] == g).astype(float)     # reference: other targets
        fit = sm.PHReg(df["reply_days"], X, status=df["replied"], strata=df["dyad"], ties="efron").fit()
        for term, b, se, p in zip(X.columns, fit.params, fit.bse, fit.pvalues):
            cox.append({"dataset": name, "term": term, "hazard_ratio": np.exp(b), "ci_lo": np.exp(b - 1.96 * se),
                        "ci_hi": np.exp(b + 1.96 * se), "p": p, "n": len(df), "replies": int(df["replied"].sum())})
    for label, rows, f in (("profile", prof, "targeting_profile.csv"), ("defense industry vs others", tests, "targeting_tests.csv"),
                           ("time to reply (hazard ratio above 1 = answered sooner)", cox, "targeting_time_to_reply.csv")):
        t = pd.DataFrame(rows)
        t.to_csv(ART / f, index=False)
        print(f"\n{label}\n{t.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
