"""Sabotage step 07: is a deniable operation answered, how fast, and is it quieter afterwards?

Uses data/processed/incidents.csv (step 06). Three sets of events throughout (the third
is the first restricted to acts with a physical effect, tiers A to D):
- "clean discrete": single dated acts that no coder flagged as doubtful, duplicated,
  missing, a standing condition or openly done (the main set);
- "all dated": every event dated to the day or week, whatever its flags (the wide set).

1. How often each kind of answer follows: public report, official attribution, arrest,
   conviction, a step aimed at Russia (summons, sanctions, expulsion, seizure, closure).
2. How fast: share answered within 7, 30, 90 and 365 days of the act.
3. What is answered: destructive against other acts, damage, border states (Fisher exact).
4. Quiet afterwards: for each act, the number of later acts in the same country within 180
   days, compared between acts met with an arrest (or a named official attribution) within
   30 days and the rest. Null: the answered label shuffled among acts in the same country,
   and in the same country and year (10,000 shuffles, seed 2026).

Writes artifacts/answered_rates.csv, answered_speed.csv, answered_tests.csv,
quiet_tests.csv, fig_answer_speed.png.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC, ART = ROOT / "data" / "processed", ROOT / "artifacts"
N_PERM, FOLLOW, QUICK = 10_000, 180, 30
LAST_DAY = pd.Timestamp("2025-12-31")          # the list's coverage ends with 2025
BORDER = {"Finland", "Estonia", "Latvia", "Lithuania", "Poland", "Norway"}


def load() -> pd.DataFrame:
    d = pd.read_csv(PROC / "incidents.csv", parse_dates=["incident_date"])
    pc = pd.read_csv(PROC / "leiden_event_countries.csv")
    pc = pc[~pc["is_sea"].astype(bool)].groupby("event_id")["place"].apply(lambda s: tuple(sorted(set(s))))
    d["countries"] = d["event_id"].map(pc).apply(lambda v: v if isinstance(v, tuple) else ())
    d["first_country"] = d["countries"].apply(lambda v: v[0] if v else "sea")
    d["border"] = d["countries"].apply(lambda v: any(c in BORDER for c in v))
    d["dated"] = d["incident_date_precision"].isin(["day", "week"])
    d["named_russia"] = d["official"] & ~d["russia_not_named"]
    d["harm"] = d["damage"].isin(["significant", "major"])
    for k, col, extra in (("arrest", "days_to_arrest", None), ("attribution", "days_to_attribution", "named_russia")):
        q = d[col].notna() & (d[col] <= QUICK)
        d[f"quick_{k}"] = q & d[extra] if extra else q
    return d


def rates(d: pd.DataFrame, sets: dict) -> pd.DataFrame:
    rows = []
    for name, m in sets.items():
        s = d[m]
        for label, col in (("official attribution or court finding", "official"), ("official naming Russia", "named_russia"), ("arrests", "arrests"),
                           ("conviction", "convicted"), ("step aimed at Russia or the means used", "outward_response")):
            k, n = int(s[col].sum()), len(s)
            lo, hi = stats.binomtest(k, n).proportion_ci()
            rows.append({"set": name, "answer": label, "events": n, "answered": k, "share": k / n, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def speed(d: pd.DataFrame, sets: dict) -> pd.DataFrame:
    rows = []
    for name, m in sets.items():
        s = d[m & (d["incident_date"] <= LAST_DAY - pd.Timedelta(days=365))]      # a full year to be answered in
        for label, col, need in (("public report", "days_to_public", None), ("official naming Russia", "days_to_attribution", "named_russia"),
                                 ("arrest", "days_to_arrest", None)):
            t = s[col].where(s[need]) if need else s[col]
            row = {"set": name, "answer": label, "events": len(s), "median_days_when_answered": float(t.median())}
            for h in (0, 7, 30, 90, 365):
                row[f"share_within_{h}d"] = float((t <= h).sum() / len(s))
            rows.append(row)
    return pd.DataFrame(rows)


def predictors(d: pd.DataFrame, sets: dict) -> pd.DataFrame:
    rows = []
    for name, m in sets.items():
        s = d[m]
        for xl, x in (("destructive act", "kinetic"), ("significant or major damage", "harm"), ("border state", "border")):
            for yl, y in (("official naming Russia", "named_russia"), ("arrests", "arrests")):
                a, b = s[s[x].astype(bool)], s[~s[x].astype(bool)]
                tab = [[int(a[y].sum()), len(a) - int(a[y].sum())], [int(b[y].sum()), len(b) - int(b[y].sum())]]
                rows.append({"set": name, "group": xl, "answer": yl, "n_in_group": len(a), "share_in_group": a[y].mean(), "n_others": len(b),
                             "share_others": b[y].mean(), "p_fisher": stats.fisher_exact(tab)[1]})
    return pd.DataFrame(rows)


def quiet(d: pd.DataFrame, sets: dict, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for name, m in sets.items():
        s = d[m & ~d["duplicate"]].sort_values(["incident_date", "event_id"]).reset_index(drop=True)
        t, cs = s["incident_date"].to_numpy(), s["countries"].tolist()
        later = np.array([sum(1 for j in range(len(s)) if j != i and set(cs[i]) & set(cs[j])
                              and 0 < (t[j] - t[i]) / np.timedelta64(1, "D") <= FOLLOW) for i in range(len(s))])
        keep = (s["incident_date"] <= LAST_DAY - pd.Timedelta(days=FOLLOW)).to_numpy()
        s, later = s[keep].reset_index(drop=True), later[keep]
        for tl, tcol in ((f"arrest within {QUICK} days", "quick_arrest"), (f"official naming Russia within {QUICK} days", "quick_attribution")):
            x = s[tcol].to_numpy(bool)
            obs = later[x].mean() - later[~x].mean()
            row = {"set": name, "answer": tl, "acts": len(s), "answered": int(x.sum()), "later_acts_if_answered": later[x].mean(),
                   "later_acts_if_not": later[~x].mean(), "difference": obs}
            for sl, strata in (("country", s["first_country"]), ("country_year", s["first_country"] + s["incident_date"].dt.year.astype(str))):
                groups = [np.flatnonzero((strata == g).to_numpy()) for g in sorted(strata.unique())]
                informative = sum(len(g) for g in groups if 0 < x[g].sum() < len(g))
                sims = np.empty(N_PERM)
                for b in range(N_PERM):
                    xs = x.copy()
                    for g in groups:
                        xs[g] = rng.permutation(x[g])
                    sims[b] = later[xs].mean() - later[~xs].mean()
                row[f"p_within_{sl}"] = float((np.abs(sims - sims.mean()) >= abs(obs - sims.mean())).mean())
                row[f"acts_that_can_move_within_{sl}"] = informative
            rows.append(row)
    return pd.DataFrame(rows)


def figure(d: pd.DataFrame, m: pd.Series) -> None:
    s = d[m & (d["incident_date"] <= LAST_DAY - pd.Timedelta(days=365))]
    days = np.arange(0, 366)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for label, col, need in (("reported in public", "days_to_public", None), ("official names Russia", "days_to_attribution", "named_russia"),
                             ("first arrest", "days_to_arrest", None)):
        t = (s[col].where(s[need]) if need else s[col]).to_numpy(float)
        ax.step(days, [(t <= k).sum() / len(s) for k in days], where="post", label=label)
    ax.set(xlim=(0, 365), ylim=(0, 1), xlabel="days since the act", ylabel="share of acts",
           title=f"How fast deniable acts are answered ({len(s)} dated acts, 2022-2024)")
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(ART / "fig_answer_speed.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    d = load()
    rng = np.random.default_rng(2026)
    sets = {"clean discrete": d["clean"] & d["discrete"], "all dated": d["dated"],
            "in scope, clean, discrete": d["in_scope"] & d["clean"] & d["discrete"]}  # tiers A-D only (step 06)
    whole = {"all events": d["event_id"] > 0, "clean": d["clean"], **sets}
    out = {"answered_rates": rates(d, whole), "answered_speed": speed(d, sets), "answered_tests": predictors(d, sets), "quiet_tests": quiet(d, sets, rng)}
    for k, v in out.items():
        v.to_csv(ART / f"{k}.csv", index=False)
        print(f"\n== {k} ==\n{v.round(3).to_string(index=False)}")
    figure(d, sets["clean discrete"])
    print("""
Caveats
- Coverage: the Leiden list only, and its dated single acts are few (about 40 clean ones).
  Every test here is weak; a null result is not evidence of no effect.
- Coverage: an act is easier to date, and likelier to be on the list at all, when arrests or
  a trial put it in the news. Answered acts are over-represented, so the answer rates are
  upper bounds on the rate for all operations.
- Coding: one coder per event; "answered" means a public, dated statement or arrest was
  found. Quiet responses (private warnings, intelligence action) are invisible.
- Design: arrests are not assigned at random. They follow the acts with identifiable local
  perpetrators and happen where a campaign is already running; the country-and-year shuffle
  removes the trend but leaves few acts free to move.
- Unobservable: operations that were never detected, and what Russia would have done anyway.""")


if __name__ == "__main__":
    main()
