"""Step 23: do the cyber regressions survive a control for time?

Recorded cyber operations, Internet access and military incidents all change over the years, so two of them can move together without any link inside
a dyad. Every regression of scripts 17, 18 and 20 is run as published, with a linear year term, and with an effect for each year. p-values come from
errors clustered by dyad and from a score test that flips the sign of whole dyads (10,000 draws), because clustered errors are too small with about
39 dyads. Design fixed before running (beads conflict-ezz.8): a finding holds if it keeps its sign and p < 0.05 (clustered) under both controls.
Years in which the outcome never, or always, occurs tell nothing under year effects and are dropped; n shows it.
Added after those results were seen: the headline comparisons of coercive operations with espionage (script 15), as a pooled odds ratio within start
years, and within dyad and year together (a much smaller sample). p-values shuffle the kind of operation within the same strata (10,000 draws).
Writes artifacts/year_trends.csv and year_headline.csv.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
kg, net, vis, rob = (importlib.import_module(m) for m in ("17_kg_comparison", "20_internet_access", "18_visibility", "15_robustness"))
ART, N_PERM = Path(__file__).resolve().parents[1] / "artifacts", 10_000


def flip(y: np.ndarray, x: np.ndarray, Z: np.ndarray, g: np.ndarray) -> float:
    f = np.asarray(sm.GLM(y, Z, family=sm.families.Binomial()).fit().fittedvalues)
    w = np.sqrt(f * (1 - f))
    e = x - Z @ np.linalg.lstsq(Z * w[:, None], x * w, rcond=None)[0]
    c = np.bincount(g, (y - f) * e)
    sign = np.random.default_rng(2026).choice([-1.0, 1.0], size=(N_PERM, len(c)))
    return float((1 + (np.abs(sign @ c) >= abs(c.sum()) - 1e-12).sum()) / (N_PERM + 1))


def fits(d: pd.DataFrame, y: str, xs: list[str], head: dict) -> list[dict]:
    out = []
    for time in ("none", "linear", "each year"):
        s, Z = d, d[xs].astype(float).assign(const=1.0)
        if time == "linear":
            Z = Z.assign(year=(d["year"] - d["year"].mean()) / d["year"].std())
        if time == "each year":
            m = d.groupby("year")[y].transform("mean")
            s = d[(m > 0) & (m < 1)]
            Z = pd.concat([s[xs].astype(float), pd.get_dummies(s["year"], prefix="y", dtype=float)], axis=1)
        g, v = pd.factorize(s["dyad"])[0], s[y].to_numpy(float)
        r = sm.GLM(v, Z, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": g})
        ci = r.conf_int()
        for x in xs:
            out.append({**head, "term": x, "time_control": time, "odds_ratio": np.exp(r.params[x]), "ci_low": np.exp(ci.loc[x, 0]), "ci_high": np.exp(ci.loc[x, 1]), "p": r.pvalues[x],
                        "p_flip": flip(v, Z[x].to_numpy(), Z.drop(columns=x).to_numpy(), g), "n": len(s), "events": int(v.sum())})
    return out


def within(d: pd.DataFrame, y: str, by: list[str]) -> dict:
    """Mantel-Haenszel odds ratio of y, coercive over espionage, within strata; p from shuffling the kind inside them."""
    d = d[d["kind"].isin(["coercive", "espionage"])].copy()
    c, v = (d["kind"] == "coercive").to_numpy(), d[y].astype(bool).to_numpy()
    g = d.groupby(by).ngroup().to_numpy() if by else np.zeros(len(d), int)
    n = np.bincount(g)
    use = np.isin(g, [k for k in range(len(n)) if 0 < c[g == k].sum() < n[k] and 0 < v[g == k].sum() < n[k]])
    k = [np.bincount(g, w, len(n)) for w in (c & v, c & ~v, ~c & v, ~c & ~v)]
    ok = np.isin(np.arange(len(n)), g[use])
    ratio = (k[0] * k[3] / n)[ok].sum() / (k[1] * k[2] / n)[ok].sum()
    rng, order = np.random.default_rng(2026), np.argsort(g, kind="stable")
    cs, vs, gs = c[order], v[order], g[order]
    expect = sum(cs[gs == j].mean() * vs[gs == j].sum() for j in range(len(n)))
    seen, hits = abs((cs & vs).sum() - expect), 0
    for _ in range(N_PERM):
        hits += abs((cs[np.lexsort((rng.random(len(cs)), gs))] & vs).sum() - expect) >= seen - 1e-9
    return {"odds_ratio": ratio, "p": (1 + hits) / (N_PERM + 1), "n_informative": int(use.sum()), "coercive_informative": int((c & use).sum()), "strata": int(ok.sum())}


def headline() -> pd.DataFrame:
    camp, eur = rob.dcid("dcid_campaigns.csv"), rob.eurepoc()
    inc = eur.dropna(subset=["kind"]).groupby("incident_id").agg(kind=("kind", "first"), dyad=("dyad", "first"), date=("date", "first"), responded=("responded", "max"), offline=("offline", "max")).reset_index()
    cases = [("next incident is a reply, DCID campaigns", rob.seq(camp), "next_is_reply"), ("next incident is a reply, EuRepoC precise dates", rob.seq(eur[~eur["date_year_only"]]), "next_is_reply"),
             ("political response, EuRepoC by incident", inc, "responded"), ("political response, EuRepoC by incident, 2021 on", inc[inc["date"].dt.year >= 2021], "responded"),
             ("tied to offline conflict, EuRepoC by incident", inc, "offline"), ("wins a concession, DCID campaigns", camp, "concession")]
    out = []
    for name, d, y in cases:
        d = d.assign(year=d["date"].dt.year)
        out += [{"comparison": name, "within": w, **within(d, y, by)} for w, by in (("nothing", []), ("dyad", ["dyad"]), ("year", ["year"]), ("dyad and year", ["dyad", "year"]))]
    return pd.DataFrame(out)


def main() -> None:
    h = headline()
    h.round(4).to_csv(ART / "year_headline.csv", index=False)
    print(h.round(3).to_string(index=False))
    rows, pan = [], kg.panel()
    for last in (2010, 2014):
        for outcome, y, xs, timing in kg.MODELS:
            rows += fits(pan[pan["year"] <= last], y, xs, {"script": 17, "years": f"2001-{last}", "outcome": outcome, "timing": timing})
    w, cow = net.internet()
    q = pan.copy()
    for side in ("actor", "target"):
        q[f"{side}_iso3"] = q[side].map(cow)
        q = q.merge(w.rename(columns={"iso3": f"{side}_iso3", "log_internet": f"{side}_internet"}), how="left", on=[f"{side}_iso3", "year"])
    q = q.dropna(subset=["actor_internet", "target_internet"])
    for c in ("actor_internet", "target_internet"):
        q[c] = (q[c] - q[c].mean()) / q[c].std()
    for last in (2010, 2014):
        for outcome, y in (("military action", "mil"), ("coercive cyber", "coer"), ("espionage", "esp")):
            rows += fits(q[q["year"] <= last], y, [f"{y}_lag", "actor_internet", "target_internet"], {"script": 20, "years": f"2001-{last}", "outcome": outcome, "timing": "Internet access"})
    e = vis.load().drop_duplicates("incident_id")
    e = e[e["speed"] != "no dated attribution"]
    e = e.assign(coercive=(e["kind"] == "coercive").astype(float), quick=(e["speed"] == "quick").astype(float), victim=e["victim_attributed"].astype(float), responded=e["responded"].astype(int), year=e["date"].dt.year)
    rows += fits(e, "responded", ["coercive", "quick", "victim"], {"script": 18, "years": f"{e['year'].min()}-{e['year'].max()}", "outcome": "political response", "timing": "by incident"})
    t = pd.DataFrame(rows)
    t.round(4).to_csv(ART / "year_trends.csv", index=False)
    key = ["script", "years", "outcome", "timing", "term"]
    a = t.pivot(index=key, columns="time_control", values=["odds_ratio", "p", "p_flip"]).round(3)
    print(a.to_string())
    print(t.groupby(["script", "years", "outcome", "timing", "time_control"])[["n", "events"]].first().unstack().to_string())


if __name__ == "__main__":
    main()
