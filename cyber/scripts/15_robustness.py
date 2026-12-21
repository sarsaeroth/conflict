"""Robustness of the P1 findings.

R1  Collapse split campaigns in DCID and re-run matching, escalation, H5, H6.
R2  Compare within dyads: is a coercive incident answered more often than an
    espionage incident *in the same dyad*? (Cochran-Mantel-Haenszel.)
R3  Leave one dyad out: drop each of the eight largest dyads in turn.
R4  EuRepoC by incident: one row per incident, not per target country.
R5  Hack-and-leak: counted as coercive in the main analysis; here as espionage,
    and dropped.
R6  EuRepoC sequence tests using only incidents whose start date is known to
    better than the year.
R7  Cross-domain rates on collapsed DCID campaigns.
R8  Benjamini-Hochberg correction across the headline tests.
R9  Compare within the year an incident started (added 2026-12-16): the mix of kinds and the recording of responses both change over the years.
R10 EuRepoC within dyad with each incident counted once (added 2026-12-16). Responses are coded per incident, so a campaign against 20 countries is
    one observation, not 20; R2's rows for EuRepoC count it 20 times and are kept only for the record.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "artifacts"
N_PERM = 10_000
CAT = {1: "coercive", 4: "coercive", 2: "espionage", 3: "espionage"}


def _mod(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def dcid(table: str) -> pd.DataFrame:
    d = pd.read_csv(PROC / table, parse_dates=["start"])
    d = d[d["initiator_side"].isin(["A", "B"])].dropna(subset=["severity", "start"])
    d = d.rename(columns={"initiator_side": "side", "start": "date"})
    d["kind"] = d["cyber_objective"].map(CAT)
    d["era"] = pd.cut(d["date"].dt.year, [1999, 2008, 2012, 2016, 2022]).astype(str)
    return d


def eurepoc() -> pd.DataFrame:
    e = pd.read_csv(PROC / "eurepoc_incidents.csv", parse_dates=["date"])
    e["era"] = pd.cut(e["date"].dt.year, [1999, 2014, 2018, 2021, 2026]).astype(str)
    return e


def seq(df: pd.DataFrame) -> pd.DataFrame:
    """Order each dyad's incidents and mark whether the next one comes from the other side."""
    df = df.sort_values(["dyad", "date", "incident_id"]).reset_index(drop=True)
    df["next_is_reply"] = df["side"] != df.groupby("dyad")["side"].shift(-1)
    return df[df.groupby("dyad").cumcount(ascending=False) > 0]


def two(check, dataset, spec, df, group, outcome, a, b) -> dict:
    x, y = df[df[group] == a][outcome].astype(bool), df[df[group] == b][outcome].astype(bool)
    t = [[int(x.sum()), int((~x).sum())], [int(y.sum()), int((~y).sum())]]
    return {"check": check, "dataset": dataset, "spec": spec, "outcome": outcome, "group_1": a, "n_1": len(x),
            "rate_1": x.mean(), "group_2": b, "n_2": len(y), "rate_2": y.mean(), "p": stats.fisher_exact(t).pvalue}


def cmh(check, dataset, spec, df, group, outcome, a, b, by="dyad") -> dict:
    tables = []
    for _, g in df[df[group].isin([a, b])].groupby(by):
        t = pd.crosstab(g[group] == a, g[outcome].astype(bool)).reindex(index=[True, False], columns=[True, False], fill_value=0)
        if t.to_numpy().sum() >= 2 and t.sum(axis=1).min() > 0:
            tables.append(t.to_numpy())
    st = StratifiedTable(tables)
    return {"check": check, "dataset": dataset, "spec": spec, "outcome": outcome, "group_1": a, "group_2": b,
            "n_1": int(sum(t.sum() for t in tables)), "n_2": len(tables),
            "odds_ratio": st.oddsratio_pooled, "p": st.test_null_odds().pvalue}


def once(check, dataset, spec, df, outcome) -> dict:
    """Difference in shares within dyads; each incident has total weight one, errors clustered by incident."""
    c, v = (df["kind"] == "coercive").to_numpy(float), df[outcome].to_numpy(float)
    w = 1 / df.groupby("incident_id")["dyad"].transform("size").to_numpy()
    f = sm.WLS(v, np.c_[c, pd.get_dummies(df["dyad"], dtype=float)], weights=w).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df["incident_id"])[0]})
    return {"check": check, "dataset": dataset, "spec": spec, "outcome": outcome, "group_1": "coercive", "group_2": "espionage", "n_1": df["incident_id"].nunique(), "n_2": df["dyad"].nunique(),
            "difference": f.params[0], "p": f.pvalues[0]}


def matching(check, dataset, spec, df, rng) -> list[dict]:
    df = df[df.groupby("dyad")["dyad"].transform("size") >= 2].sort_values(["dyad", "date", "incident_id"]).reset_index(drop=True)
    dy, sev = df["dyad"].to_numpy(), df["severity"].to_numpy()
    same = dy[1:] == dy[:-1]
    groups = list(df.groupby(["dyad", "side", "era"]).indices.values())
    delta = (sev[1:] - sev[:-1])[same]
    obs = {"matching": (delta == 0).mean(), "escalation": (delta > 0).mean()}
    sims = {k: np.empty(N_PERM) for k in obs}
    for i in range(N_PERM):
        s = sev.copy()
        for idx in groups:
            s[idx] = rng.permutation(s[idx])
        dl = (s[1:] - s[:-1])[same]
        sims["matching"][i], sims["escalation"][i] = (dl == 0).mean(), (dl > 0).mean()
    return [{"check": check, "dataset": dataset, "spec": spec, "outcome": k, "n_1": int(same.sum()), "rate_1": o,
             "group_2": "expected by chance", "rate_2": sims[k].mean(),
             "p": (np.sum(np.abs(sims[k] - sims[k].mean()) >= abs(o - sims[k].mean())) + 1) / (N_PERM + 1)}
            for k, o in obs.items()]


def main() -> None:
    rng = np.random.default_rng(2026)
    raw, camp, eur = dcid("dcid_v2_normalized.csv"), dcid("dcid_campaigns.csv"), eurepoc()
    rows: list[dict] = []
    for d in (raw, camp, eur):
        d["sev"] = np.where(d["severity"] >= (4 if d is not eur else 3), "high severity", "low severity")
    H5 = ("kind", "next_is_reply", "coercive", "espionage")
    H6 = ("sev", "next_is_reply", "high severity", "low severity")

    # R1 collapsed campaigns
    for spec, d in (("as recorded", raw), ("campaigns collapsed", camp)):
        rows += matching("R1 split campaigns", "DCID", spec, d, rng)
        rows.append(two("R1 split campaigns", "DCID", spec, seq(d), *H5))
        rows.append(two("R1 split campaigns", "DCID", spec, seq(d), *H6))
        rows.append(two("R1 split campaigns", "DCID", spec, d, "kind", "concession", "coercive", "espionage"))

    # R6 date precision (defined early: used below as the preferred EuRepoC sequence sample)
    precise = eur[~eur["date_year_only"]]
    for spec, d in (("all dates", eur), ("date known to month or better", precise)):
        rows.append(two("R6 date precision", "EuRepoC", spec, seq(d), *H5))
        rows.append(two("R6 date precision", "EuRepoC", spec, seq(d), *H6))
        rows += matching("R6 date precision", "EuRepoC", spec, d, rng)

    # R2 within dyad
    for name, d in (("DCID", camp), ("EuRepoC", eur), ("EuRepoC precise dates", precise)):
        rows.append(cmh("R2 within dyad", name, "stratified by dyad", seq(d), *H5))
    rows.append(cmh("R2 within dyad", "EuRepoC", "stratified by dyad", eur.dropna(subset=["kind"]), "kind", "responded", "coercive", "espionage"))
    rows.append(cmh("R2 within dyad", "EuRepoC", "stratified by dyad", eur.dropna(subset=["kind"]), "kind", "offline", "coercive", "espionage"))

    # R3 leave one dyad out
    for name, d, tests in (("DCID", camp, [H5]), ("EuRepoC", eur, [H5, ("kind", "responded", "coercive", "espionage"),
                                                                     ("kind", "offline", "coercive", "espionage")])):
        top = d["dyad"].value_counts().head(8).index
        for t in tests:
            for dyad in top:
                sub = d[d["dyad"] != dyad]
                frame = seq(sub) if t[1] == "next_is_reply" else sub.dropna(subset=["kind"])
                rows.append(two("R3 leave one dyad out", name, f"without {dyad}", frame, *t))

    # R4 one row per incident
    inc = eur.dropna(subset=["kind"]).groupby("incident_id").agg(kind=("kind", "first"), responded=("responded", "max"),
                                                                 offline=("offline", "max")).reset_index()
    rows.append(two("R4 by incident", "EuRepoC", "one row per incident", inc, "kind", "responded", "coercive", "espionage"))
    rows.append(two("R4 by incident", "EuRepoC", "one row per incident", inc, "kind", "offline", "coercive", "espionage"))
    tg = _mod("13_targeting").load_eurepoc().dropna(subset=["kind"])
    tg["espionage"] = tg["kind"] == "espionage"
    order = {"military": 0, "defense industry": 1, "civilian government": 2, "other": 3}
    ti = tg.assign(o=tg["group"].map(order)).sort_values("o").groupby("incident_id").agg(
        group=("group", "first"), espionage=("espionage", "first"), good_outcome=("good_outcome", "max")).reset_index()
    for other in ("military", "civilian government"):
        rows.append(two("R4 by incident", "EuRepoC", "one row per incident", ti, "group", "espionage", "defense industry", other))
        rows.append(two("R4 by incident", "EuRepoC", "one row per incident", ti, "group", "good_outcome", "defense industry", other))

    # R5 hack-and-leak
    for spec, fix in (("hack-and-leak as espionage", "espionage"), ("hack-and-leak dropped", np.nan)):
        alt = eur.copy()
        alt.loc[alt["operation_type"] == "Hack and leak", "kind"] = fix
        alt = alt.dropna(subset=["kind"])
        rows.append(two("R5 hack-and-leak", "EuRepoC", spec, seq(alt), *H5))
        rows.append(two("R5 hack-and-leak", "EuRepoC", spec, alt, "kind", "responded", "coercive", "espionage"))
        rows.append(two("R5 hack-and-leak", "EuRepoC", spec, alt, "kind", "offline", "coercive", "espionage"))

    # R9 within the start year, and R10 each incident counted once
    incy = inc.merge(eur.drop_duplicates("incident_id")[["incident_id", "date"]], on="incident_id")
    for name, d, outcome in (("DCID", seq(camp), "next_is_reply"), ("EuRepoC precise dates", seq(precise), "next_is_reply"), ("EuRepoC by incident", incy, "responded"),
                             ("EuRepoC by incident", incy, "offline"), ("DCID", camp, "concession")):
        rows.append(cmh("R9 within year", name, "stratified by start year", d.assign(year=d["date"].dt.year), "kind", outcome, "coercive", "espionage", by="year"))
    for outcome in ("responded", "offline"):
        rows.append(once("R10 incidents counted once", "EuRepoC", "within dyad", eur.dropna(subset=["kind"]), outcome))

    # R7 cross-domain on collapsed campaigns
    xd, chk = _mod("08_cross_domain"), _mod("10_cross_domain_checks")
    xd.N_PERM = 5_000
    for spec, table in (("as recorded", "dcid_v2_normalized.csv"), ("campaigns collapsed", "dcid_campaigns.csv")):
        ev = chk.load_events(table)
        kin = ev[ev["domain"] == "kinetic"]
        for kind in ("coercive", "espionage"):
            c = ev[(ev["domain"] == "cyber") & (ev["kind"] == kind)]
            for label, trig, fol in ((f"{kind} -> military, 90 days", c, kin), (f"military -> {kind}, 90 days", kin, c)):
                r = xd.follow_rate(trig, fol, "target", 90, "span", rng)
                rows.append({"check": "R7 cross-domain", "dataset": "DCID + MID", "spec": spec, "outcome": label,
                             "n_1": r["n_triggers"], "rate_1": r["observed"], "group_2": "expected by chance",
                             "rate_2": r["null"], "p": r["p_one_sided"]})

    out = pd.DataFrame(rows)
    out.to_csv(ART / "robustness.csv", index=False)
    pd.set_option("display.width", 230); pd.set_option("display.max_rows", 200)
    cols = ["check", "dataset", "spec", "outcome", "group_1", "n_1", "rate_1", "group_2", "n_2", "rate_2", "odds_ratio", "difference", "p"]
    print(out[cols].round(4).to_string(index=False))

    # R8 Benjamini-Hochberg across the headline tests, in their most defensible form
    def pick(check, dataset, spec, outcome, g1=None):
        m = out[(out.check == check) & (out.dataset == dataset) & (out.spec == spec) & (out.outcome == outcome)]
        if g1:
            m = m[m.group_1 == g1]
        return float(m["p"].iloc[0])
    xk = pd.read_csv(ART / "cross_domain_by_kind.csv")
    dd = pd.read_csv(ART / "cyber_during_disputes.csv")
    tm = pd.read_csv(ART / "timing_matching_by_gap.csv")
    head = [
        ("Severity matching above chance, DCID campaigns", pick("R1 split campaigns", "DCID", "campaigns collapsed", "matching")),
        ("Severity matching above chance, DCID pairs over 30 days apart", float(tm[(tm.dataset == "DCID") & (tm.gap == "all over 30 days")].p_one_sided.iloc[0])),
        ("Severity matching above chance, EuRepoC precise dates", pick("R6 date precision", "EuRepoC", "date known to month or better", "matching")),
        ("Escalation differs from chance, DCID campaigns", pick("R1 split campaigns", "DCID", "campaigns collapsed", "escalation")),
        ("Escalation differs from chance, EuRepoC precise dates", pick("R6 date precision", "EuRepoC", "date known to month or better", "escalation")),
        ("Coercive answered more than espionage, DCID within year", pick("R9 within year", "DCID", "stratified by start year", "next_is_reply")),
        ("Coercive answered more than espionage, DCID within dyad", pick("R2 within dyad", "DCID", "stratified by dyad", "next_is_reply")),
        ("Coercive answered more than espionage, EuRepoC within year", pick("R9 within year", "EuRepoC precise dates", "stratified by start year", "next_is_reply")),
        ("Coercive answered more than espionage, EuRepoC within dyad", pick("R2 within dyad", "EuRepoC precise dates", "stratified by dyad", "next_is_reply")),
        ("High severity answered more than low, DCID campaigns", pick("R1 split campaigns", "DCID", "campaigns collapsed", "next_is_reply", "high severity")),
        ("High severity answered more than low, EuRepoC precise dates", pick("R6 date precision", "EuRepoC", "date known to month or better", "next_is_reply", "high severity")),
        ("Coercive wins concessions more than espionage, DCID within year", pick("R9 within year", "DCID", "stratified by start year", "concession")),
        ("Coercive draws political response more, EuRepoC within year", pick("R9 within year", "EuRepoC by incident", "stratified by start year", "responded")),
        ("Coercive draws political response more, EuRepoC within dyad", pick("R10 incidents counted once", "EuRepoC", "within dyad", "responded")),
        ("Coercive tied to offline conflict more, EuRepoC within year", pick("R9 within year", "EuRepoC by incident", "stratified by start year", "offline")),
        ("Coercive tied to offline conflict more, EuRepoC within dyad", pick("R10 incidents counted once", "EuRepoC", "within dyad", "offline")),
        ("Coercive cyber followed by military action, DCID campaigns", pick("R7 cross-domain", "DCID + MID", "campaigns collapsed", "coercive -> military, 90 days")),
        ("Military action followed by coercive cyber, DCID campaigns", pick("R7 cross-domain", "DCID + MID", "campaigns collapsed", "military -> coercive, 90 days")),
        ("Espionage followed by military action, DCID campaigns", pick("R7 cross-domain", "DCID + MID", "campaigns collapsed", "espionage -> military, 90 days")),
        ("Coercive cyber starts during a militarized dispute, DCID", float(dd[dd.cyber_kind == "coercive"].p_one_sided.iloc[0])),
        ("Cross-domain link survives within-year shift (coercive -> military)", float(xk[(xk.cyber_kind == "coercive") & (xk.sequence == "cyber -> military") & (xk.follow_up_by == "target") & (xk.window_days == 90) & (xk.null_shift == "year")].p_one_sided.iloc[0])),
        ("Defense industry more espionage than military, EuRepoC by incident", pick("R4 by incident", "EuRepoC", "one row per incident", "espionage", "defense industry")),
    ]
    h = pd.DataFrame(head, columns=["test", "p"])
    h["p_adjusted"] = multipletests(h["p"], method="fdr_bh")[1]
    h["p_any_dependence"] = multipletests(h["p"], method="fdr_by")[1]  # Benjamini-Yekutieli: holds however the tests depend on each other
    h["survives_5pct"] = h["p_adjusted"] < 0.05
    h.to_csv(ART / "headline_tests_adjusted.csv", index=False)
    print("\n", h.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
