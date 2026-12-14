"""Sabotage step 04: do operations against a state follow its aid to Ukraine?

Step 03 found that targets follow size and nearness, with aid adding little. That used
whole-period totals. This takes timing: in the months after a state announces military
aid, is it hit more than in its other months?

Unit: state-month, 31 European states, February 2022 to December 2025. Outcome: Leiden
events dated to that single month naming the state (operations coded as spans of months are
left out; they have no start month to speak of). Exposure: military aid announcements by
that state in the three months before. The comparison is within state and within month
(Poisson with state and month effects, standard errors clustered by state), so a state that
is both generous and much targeted does not create the result, and neither does 2024.

Null by permutation: each state's aid series is rotated by a random number of months
(10,000 draws), which keeps how much each state gave and how bunched its announcements were
and breaks only the timing against events. As a check on direction, the same test is run
with aid in the three months AFTER; if that is as strong, aid is not leading.

Reads data/processed/leiden_events.csv, leiden_event_countries.csv, aid_announcements.csv,
aid_country_summary.csv. Writes artifacts/after_aid_tests.csv, after_aid_by_exposure.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
PROC, ART = ROOT / "data" / "processed", ROOT / "artifacts"
N_PERM, WINDOW = 10_000, 3


def panel() -> pd.DataFrame:
    ev = pd.read_csv(PROC / "leiden_events.csv")
    pc = pd.read_csv(PROC / "leiden_event_countries.csv").merge(ev, on="event_id")
    pc = pc[~pc["is_span"] & pc["month"].notna()]
    pc["ym"] = pd.PeriodIndex.from_fields(year=pc["year"].astype(int), month=pc["month"].astype(int), freq="M")
    cs = pd.read_csv(PROC / "aid_country_summary.csv")
    states = sorted(cs[(cs["in_europe"] == 1) & ~cs["donor"].str.startswith("EU (")]["donor"])
    months = pd.period_range("2022-02", "2025-12", freq="M")
    aid = pd.read_csv(PROC / "aid_announcements.csv")
    aid = aid[aid["military"]]
    aid["ym"] = pd.to_datetime(aid["date"]).dt.to_period("M")
    grid = pd.MultiIndex.from_product([states, months], names=["state", "ym"])
    d = pd.DataFrame(index=grid).reset_index()
    for name, sub in (("events", pc), ("kinetic", pc[pc["kinetic"]])):
        d[name] = d.set_index(["state", "ym"]).index.map(sub.groupby(["place", "ym"]).size()).fillna(0).astype(int)
    full = pd.MultiIndex.from_product([states, pd.period_range("2021-10", "2026-04", freq="M")], names=["state", "ym"])
    a = aid.groupby(["donor", "ym"]).size().reindex(full, fill_value=0)
    d["aid"] = d.set_index(["state", "ym"]).index.map(a).astype(int)
    before = a.groupby(level=0).transform(lambda s: s.shift(1).rolling(WINDOW).sum())
    after = a.groupby(level=0).transform(lambda s: s[::-1].shift(1).rolling(WINDOW).sum()[::-1])
    d["aid_before"] = d.set_index(["state", "ym"]).index.map(before).astype(int)
    d["aid_after"] = d.set_index(["state", "ym"]).index.map(after).astype(int)
    return d


def rate_ratio(d: pd.DataFrame, y: str, x: str) -> tuple[float, float, float, float]:
    keep = d.groupby("state")[y].transform("sum") > 0          # a state never hit tells nothing within itself
    s = d[keep]
    X = pd.concat([s[[x]].astype(float), pd.get_dummies(s["state"], drop_first=True, dtype=float),
                   pd.get_dummies(s["ym"].astype(str), drop_first=True, dtype=float)], axis=1)
    m = sm.GLM(s[y], sm.add_constant(X), family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s["state"])[0]})
    ci = m.conf_int().loc[x]
    return float(np.exp(m.params[x])), float(np.exp(ci[0])), float(np.exp(ci[1])), float(m.pvalues[x])


def permutation(d: pd.DataFrame, y: str, x: str, rng: np.random.Generator) -> tuple[float, float]:
    """Events in months with any aid in the window, per month, over the same for months without."""
    Y = d.pivot(index="state", columns="ym", values=y).to_numpy()
    A = (d.pivot(index="state", columns="ym", values=x).to_numpy() > 0)

    def stat(a: np.ndarray) -> float:
        return (Y[a].sum() / a.sum()) / (Y[~a].sum() / (~a).sum())
    obs, n = stat(A), A.shape[1]
    draws = np.empty(N_PERM)
    for i in range(N_PERM):
        shifts = rng.integers(1, n, size=A.shape[0])
        draws[i] = stat(np.stack([np.roll(A[k], shifts[k]) for k in range(A.shape[0])]))
    return obs, float((np.sum(draws >= obs) + 1) / (N_PERM + 1))


def main() -> None:
    d = panel()
    rng = np.random.default_rng(2026)
    rows = []
    for y, ylabel in (("events", "all single-month events"), ("kinetic", "destructive events only")):
        for x, xlabel in (("aid_before", "military aid announced in the three months before"), ("aid_after", "military aid announced in the three months after (check on direction)")):
            rr, lo, hi, p = rate_ratio(d, y, x)
            raw, pperm = permutation(d, y, x, rng)
            rows.append({"outcome": ylabel, "exposure": xlabel, "state_months": len(d), "events": int(d[y].sum()),
                         "rate_ratio_per_announcement": rr, "ci_low": lo, "ci_high": hi, "p_model": p,
                         "raw_ratio_any_aid_vs_none": raw, "p_rotation": pperm})
    t = pd.DataFrame(rows)
    t.to_csv(ART / "after_aid_tests.csv", index=False)
    d["exposure"] = pd.cut(d["aid_before"], [-1, 0, 1, 3, 99], labels=["none", "one", "two or three", "four or more"])
    e = d.groupby("exposure", observed=True).agg(state_months=("events", "size"), events=("events", "sum"), destructive=("kinetic", "sum")).reset_index()
    e["events_per_100_state_months"] = 100 * e["events"] / e["state_months"]
    e.to_csv(ART / "after_aid_by_exposure.csv", index=False)
    print(t.round(3).to_string(index=False))
    print("\nmilitary aid announcements in the three months before\n", e.round(2).to_string(index=False))
    print("""
Caveats
- Coverage: 96 single-month events on one list; the 49 operations coded as spans are left out.
- Coding: months, not days, so 'before' means earlier calendar months and an operation in the
  same month as an announcement is counted on neither side. An announcement is not a
  delivery. An event naming several states counts in each.
- Unobservable: planning time. An arson attack recruited over a messaging app can follow a
  decision in weeks; a cable cut needs a ship in place. A three-month window fits the first.""")


if __name__ == "__main__":
    main()
