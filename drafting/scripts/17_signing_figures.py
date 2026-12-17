"""Drafting step 17: officials' and other public figures on contracts signed by region, set beside payments and beside the counts read off charts.

Rules fixed in conflict-zdj.5.31 before collecting: a test needs 15 regions with two separate periods of the same kind. Fewer have them, so this describes and does not test.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
step13 = importlib.import_module("13_bonus_tests")
RAW, OUT, ART = step13.RAW, step13.OUT, step13.ART


def day(s: str, end: bool) -> pd.Timestamp:
    """A date given to the month means its first or last day."""
    t = pd.Timestamp(s)
    return t + pd.offsets.MonthEnd(0) if end and len(s) == 7 else t


def main() -> None:
    r, pay, _, _ = step13.load()
    f = pd.read_csv(RAW / "handcoded_signings" / "figures.csv", dtype={"start": str, "end": str})
    use = f[f.scope.eq("region") & f.signed.notna() & f.seen_on_page.eq("yes")].copy()
    use["start_day"], use["end_day"] = [day(s, False) for s in use.start], [day(s, True) for s in use.end]
    use["days"] = (use.end_day - use.start_day).dt.days + 1
    use["year"] = use.end_day.dt.year
    # one figure per region, kind and calendar year, so periods never overlap: the longest span, then the latest statement
    best = use[(use.days >= 28) & use.start_day.dt.year.eq(use.year)].sort_values(["days", "said_on"]).groupby(["code", "kind", "year"]).tail(1).copy()
    best["per_day"] = best.signed / best.days
    best["per_year_share_of_men"] = best.per_day * 365 / r.men.reindex(best.code).to_numpy()
    best["payment_million"] = [np.exp(pay.loc[c, pd.period_range(a, min(b, pay.columns[-1].end_time), freq="M")]).mean() / 1e6 for c, a, b in zip(best.code, best.start_day, best.end_day)]
    best = best.sort_values(["code", "kind", "year"])
    cols = ["code", "kind", "start", "end", "signed", "per_day", "per_year_share_of_men", "payment_million"]
    best[cols].round(4).to_csv(ART / "russia_figures_by_year.csv", index=False)
    print(best[cols].round(4).to_string(index=False))

    g = best.groupby(["code", "kind"])
    two = [k for k, d in g if len(d) > 1]
    rows = []
    for code, kind in two:
        d = g.get_group((code, kind))
        a, b = d.iloc[0], d.iloc[-1]
        rows.append((code, kind, a.year, b.year, b.per_day / a.per_day, b.payment_million / a.payment_million))
    c = pd.DataFrame(rows, columns=["code", "kind", "first", "last", "signings_ratio", "payment_ratio"])
    c.round(3).to_csv(ART / "russia_figures_change.csv", index=False)
    print(f"{c.code.nunique()} regions with two periods of one kind; a test needed 15")
    print(c.round(2).to_string(index=False))

    s = pd.read_csv(OUT / "russia_signings.csv", index_col=0)
    rows = []
    for x in best.itertuples():
        for period, (a, b) in {"2023 to mid-2024": ("2023-01-01", "2024-06-30"), "late 2024": ("2024-10-01", "2024-12-31")}.items():
            inside = (min(x.end_day, pd.Timestamp(b)) - max(x.start_day, pd.Timestamp(a))).days + 1
            if inside >= .5 * x.days and pd.notna(s.loc[x.code, period]):
                rows.append((x.code, x.kind, x.start, x.end, period, x.per_day, s.loc[x.code, period], x.per_day / s.loc[x.code, period]))
    v = pd.DataFrame(rows, columns=["code", "kind", "start", "end", "chart_period", "stated_per_day", "chart_per_day", "ratio"])
    v.round(3).to_csv(ART / "russia_figures_against_charts.csv", index=False)
    print(v.round(2).to_string(index=False))
    print(f"median stated over chart: {v.ratio.median():.2f} ({len(v)} figures, {v.code.nunique()} regions)")

    # one region with a count for every month: Vladimir, May 2023 to August 2024 (conflict-zdj.5.32; description only)
    z = f[f.code.eq("VLA") & f.kind.eq("press tally") & f.start.eq(f.end)].set_index("start").signed.sort_index()
    months = pd.period_range("2023-05", "2024-08", freq="M")
    z = pd.DataFrame({"sent": z.reindex(months.astype(str)).to_numpy(), "payment_million": (np.exp(pay.loc["VLA", months]) / 1e6).to_numpy()}, index=months)
    z.index.name = "month"
    z.round(3).to_csv(ART / "russia_vladimir_months.csv")
    print(z.round(3).to_string())
    for m in ("2023-05", "2023-06", "2023-07", "2023-08"):
        later = pd.Period(m) + 12
        print(m, "to", later, "sent x", round(z.sent[later] / z.sent[pd.Period(m)], 2), "payment x", round(z.payment_million[later] / z.payment_million[pd.Period(m)], 2))
    summer = [z[f"{y}-05":f"{y}-08"] for y in (2023, 2024)]
    print("May to August:", summer[0].sent.sum(), "then", summer[1].sent.sum(), "| mean payment", summer[0].payment_million.mean().round(3), "then", summer[1].payment_million.mean().round(3))

    t = f[f.target.notna() & f.scope.isin(["region"])].copy()
    t["target_share_of_men"] = t.target / r.men.reindex(t.code).to_numpy()
    t[["code", "start", "end", "target", "signed", "percent_of_target", "kind", "target_share_of_men"]].round(4).to_csv(ART / "russia_figures_targets.csv", index=False)
    print(t[["code", "start", "end", "target", "target_share_of_men"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
