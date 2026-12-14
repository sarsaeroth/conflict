"""Sabotage step 08: three tests that separate the readings of deniable action.

The theory section of the notebook sets out four readings. Each predicts something
different in the dated incident table (data/processed/incidents.csv, step 06):

1. Signal: acts answer a specific offence, so they should follow the target state's own
   military aid announcements within days. Test: for every dated act, count that
   country's military aid announcements in the 30 days before it; compare the total with
   the same count after shifting each country's acts by a random number of days
   (rotation, wrapping round the study window; 10,000 shifts, seed 2026). Day-level
   version of step 04's month-level test.
2. Brinkmanship: acts should grow riskier over time. Test: among in-scope clean events,
   is the share that are violent or destructive (tiers A and B), and the share doing
   significant damage, higher in later years? (logistic trend in year; Fisher, 2022-23
   against 2024-25).
3. Face-saving on the target's side: governments should answer in ways that avoid naming
   or confronting the sender. Test: how the kind of answer differs by the kind of act
   (tier), and how long officials take to name Russia after an act is public.

(The cost-imposition reading predicts targets chosen for what they contribute to the war,
whatever the timing: step 03.)

Writes artifacts/lens_trigger_daily.csv, lens_trigger_null.csv, lens_escalation.csv,
lens_response_by_tier.csv, lens_naming_delay.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC, ART = ROOT / "data" / "processed", ROOT / "artifacts"
N_PERM = 10_000
START, END = pd.Timestamp("2022-02-24"), pd.Timestamp("2025-12-31")


def acts_by_country(d: pd.DataFrame) -> pd.DataFrame:
    pc = pd.read_csv(PROC / "leiden_event_countries.csv")
    pc = pc[~pc["is_sea"].astype(bool)].rename(columns={"place": "country"})
    return d.merge(pc[["event_id", "country"]], on="event_id")


def trigger(d: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    aid = pd.read_csv(PROC / "aid_announcements.csv", parse_dates=["date"])
    span = (END - START).days + 1
    rows, nulls = [], []
    sets = {"in scope, clean, dated": d["in_scope"] & d["clean"] & d["discrete"], "all dated": d["incident_date_precision"].isin(["day", "week"])}
    for sname, m in sets.items():
        a = acts_by_country(d[m & ~d["duplicate"] & d["incident_date"].between(START, END)])
        for ename, em in (("military aid", aid["military"]), ("heavy weapons", aid["heavy_weapon"])):
            ann = {c: np.sort(((g["date"] - START).dt.days).to_numpy()) for c, g in aid[em].groupby("donor")}
            for window in (14, 30):
                def total(days_by_country: dict) -> int:
                    t = 0
                    for c, days in days_by_country.items():
                        x = ann.get(c)
                        if x is None:
                            continue
                        t += int((np.searchsorted(x, days, "left") - np.searchsorted(x, days - window, "left")).sum())
                    return t
                obs_days = {c: ((g["incident_date"] - START).dt.days).to_numpy() for c, g in a.groupby("country")}
                obs = total(obs_days)
                countries = sorted(obs_days)
                sims = np.empty(N_PERM)
                for b in range(N_PERM):
                    sims[b] = total({c: (obs_days[c] + rng.integers(1, span)) % span for c in countries})
                rows.append({"set": sname, "trigger": ename, "window_days": window, "act_country_pairs": int(sum(len(v) for v in obs_days.values())),
                             "announcements_before_acts": obs, "expected_if_unrelated": sims.mean(), "ratio": obs / sims.mean(),
                             "p_more_than_chance": float((sims >= obs).mean()), "p_two_sided": float((np.abs(sims - sims.mean()) >= abs(obs - sims.mean())).mean())})
                if sname.startswith("in scope") and ename == "military aid" and window == 30:
                    nulls.append(pd.DataFrame({"simulated_total": sims.astype(int), "observed": obs}))
    return pd.DataFrame(rows), nulls[0]


def escalation(d: pd.DataFrame) -> pd.DataFrame:
    s = d[d["in_scope"] & d["clean"]].copy()
    s["violent_or_destructive"] = s["tier"].isin(["A", "B"])
    s["heavy_damage"] = s["damage"].isin(["significant", "major"])
    rows = []
    for y, g in s.groupby("year"):
        rows.append({"row": str(y), "events": len(g), "violent_or_destructive": g["violent_or_destructive"].mean(), "heavy_damage": g["heavy_damage"].mean(),
                     "hired_or_recruited_agents": g["perpetrator_type"].isin(["recruited_locals", "proxies_abroad"]).mean()})
    out = pd.DataFrame(rows)
    for col in ("violent_or_destructive", "heavy_damage"):
        fit = sm.Logit(s[col].astype(float), sm.add_constant(s["year"] - 2022)).fit(disp=0)
        early, late = s[s["year"] <= 2023], s[s["year"] >= 2024]
        tab = [[int(late[col].sum()), len(late) - int(late[col].sum())], [int(early[col].sum()), len(early) - int(early[col].sum())]]
        out = pd.concat([out, pd.DataFrame([{"row": f"trend in {col}: odds ratio per year {np.exp(fit.params.iloc[1]):.2f} (p={fit.pvalues.iloc[1]:.3f}); "
                                                    f"2024-25 {late[col].mean():.2f} v 2022-23 {early[col].mean():.2f} (Fisher p={stats.fisher_exact(tab)[1]:.3f})",
                                             "events": len(s)}])], ignore_index=True)
    return out


def by_tier(d: pd.DataFrame) -> pd.DataFrame:
    s = d[d["in_scope"] & d["clean"]].copy()
    s["named_russia"] = s["official"] & ~s["russia_not_named"]
    s["kind"] = s["tier"].map({"A": "violence or destruction (A, B)", "B": "violence or destruction (A, B)", "C": "interference without damage (C)", "D": "means acquired, not used (D)"})
    rows = []
    for ans in ("named_russia", "arrests", "convicted", "outward_response"):
        tab = pd.crosstab(s["kind"], s[ans].astype(bool)).reindex(columns=[False, True], fill_value=0)
        p = stats.fisher_exact(tab.to_numpy()).pvalue if tab.shape == (2, 2) else stats.chi2_contingency(tab.to_numpy())[1]
        pexact = stats.permutation_test((pd.factorize(s["kind"])[0], s[ans].astype(int).to_numpy()),
                                        lambda x, y: stats.chi2_contingency(pd.crosstab(x, y).to_numpy())[0] if len(set(y)) > 1 else 0.0,
                                        permutation_type="pairings", n_resamples=N_PERM, alternative="greater", random_state=np.random.default_rng(2026)).pvalue
        row = {"answer": ans, "p_chi_square": p, "p_permutation": pexact}
        for k in tab.index:
            row[k] = tab.loc[k, True] / tab.loc[k].sum()
            row[k + " n"] = int(tab.loc[k].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def naming_delay(d: pd.DataFrame) -> pd.DataFrame:
    s = d[d["clean"] & d["in_scope"] & d["official"] & ~d["russia_not_named"]].copy()
    s["gap"] = (s["first_official_attribution_date"] - s["public_date"]).dt.days
    s = s[s["gap"].notna()]
    rows = []
    for name, g in (("all", s), ("border states", s[s["border"]]), ("other states", s[~s["border"]])):
        rows.append({"group": name, "events": len(g), "median_days_from_public_report_to_naming": g["gap"].median(),
                     "named_same_day_or_before": (g["gap"] <= 0).mean(), "named_within_30_days": (g["gap"] <= 30).mean()})
    out = pd.DataFrame(rows)
    out["p_border_v_other_mann_whitney"] = stats.mannwhitneyu(s.loc[s["border"], "gap"], s.loc[~s["border"], "gap"]).pvalue
    return out


def main() -> None:
    d = pd.read_csv(PROC / "incidents.csv", parse_dates=["incident_date", "public_date", "first_official_attribution_date"])
    border = {"Finland", "Estonia", "Latvia", "Lithuania", "Poland", "Norway"}
    d["border"] = d["places"].fillna("").apply(lambda p: any(c.strip() in border for c in p.split(";")))
    rng = np.random.default_rng(2026)
    trig, null = trigger(d, rng)
    out = {"lens_trigger_daily": trig, "lens_trigger_null": null, "lens_escalation": escalation(d), "lens_response_by_tier": by_tier(d), "lens_naming_delay": naming_delay(d)}
    for k, v in out.items():
        v.to_csv(ART / f"{k}.csv", index=False)
        if k != "lens_trigger_null":
            print(f"\n== {k} ==\n{v.round(3).to_string(index=False)}")
    print("""
Caveats
- Coverage: one list, one sender, about 55 clean in-scope events (31 dated to the day).
  These tests can detect only large effects.
- Coverage: the list is about half complete for its latest year (step 05), which pulls any
  trend over time downwards at the end; 2022 has almost no dated acts.
- Coding: tiers and flags are a reader's judgement; aid announcements are dated by Kiel to
  the announcement, which may come after the decision Russia is supposed to be answering.
- Design: aid announcements are frequent (several a month for many donors), so nearly every
  act has one shortly before it; the rotation null allows for this, but it also means the
  test has little contrast to work with.
- Unobservable: other offences Russia might be answering (sanctions, expulsions, strike
  permissions, arrests of its agents), and acts never detected.""")


if __name__ == "__main__":
    main()
