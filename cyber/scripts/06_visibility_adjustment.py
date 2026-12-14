"""Method demo on DCID v2.0: separate real dyad-level escalation from
global visibility-curve growth.

Idea: for each year y and dyad d, compute n_d_y (incident count) and
N_y (global count). Compute share_d_y = n_d_y / N_y. If a dyad's
share is rising over time, that's evidence of real escalation beyond
the visibility curve. If share is flat, the dyad is just keeping pace
with overall coverage growth.

Done separately for espionage and coercive subsets, since visibility
bias affects each differently.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
ART = Path(__file__).resolve().parents[1] / "artifacts"


def yearly_share(df: pd.DataFrame, dyads_to_show: list[str], leave_one_out: bool = False) -> pd.DataFrame:
    """Per-year share of incidents by dyad.

    If leave_one_out=True, denominator for dyad d in year y is
    (global_y - n_d_y), i.e. d's count over everyone else's count.
    This removes d's own contribution from the baseline so that a
    dominant dyad isn't dividing itself by itself.
    """
    counts = df.groupby(["year", "dyad"]).size().unstack(fill_value=0)
    global_n = counts.sum(axis=1)
    if leave_one_out:
        # share_d_y = n_d_y / (N_y - n_d_y); same as ratio to everyone else
        others = counts.rsub(global_n, axis=0)
        share = counts.div(others.replace(0, np.nan), axis=0)
    else:
        share = counts.div(global_n, axis=0)
    return share[[d for d in dyads_to_show if d in share.columns]]


def trend_test(share_series: pd.Series) -> dict:
    s = share_series.dropna()
    if len(s) < 5:
        return {"n_years": len(s), "slope_per_yr": np.nan, "p": np.nan, "rho": np.nan}
    yrs = np.asarray(s.index, dtype=float)
    vals = s.values
    slope, intercept, r, p, _ = stats.linregress(yrs, vals)
    rho, p_sp = stats.spearmanr(yrs, vals)
    return {"n_years": len(s), "slope_per_yr": float(slope), "p": float(p), "rho": float(rho), "p_sp": float(p_sp)}


def main() -> None:
    df = pd.read_csv(PROC / "dcid_v2_normalized.csv", parse_dates=["start", "end"])
    df["dyad"] = df["dyad"].astype(str)
    df["year"] = df["start"].dt.year
    df["category"] = np.where(df["cyber_objective"].isin([2, 3]), "espionage",
                       np.where(df["cyber_objective"].isin([1, 4]), "coercive", "unknown"))

    print("=== Global incident counts per year (the 'visibility curve') ===")
    yearly = df.groupby(["year", "category"]).size().unstack(fill_value=0)
    yearly["total"] = yearly.sum(axis=1)
    print(yearly.to_string())
    print()

    # Visibility-curve growth rates
    yrs = yearly.index.values.astype(float)
    for cat in ["espionage", "coercive", "total"]:
        slope, intercept, r, p, _ = stats.linregress(yrs, yearly[cat].values)
        print(f"  Global {cat:>10}  slope = {slope:+.2f} incidents/yr  R^2 = {r*r:.3f}  p = {p:.4g}")
    print()

    top_dyads = df.groupby("dyad").size().sort_values(ascending=False).head(8).index.astype(str).tolist()
    name_for = df.drop_duplicates("dyad").set_index("dyad")[["state_a", "state_b"]]

    for cat in ["espionage", "coercive"]:
        sub = df[df["category"] == cat]
        for loo_flag, loo_label in [(False, "share (raw)"), (True, "share vs everyone else (LOO)")]:
            print(f"\n=== {loo_label} among top-8 dyads — {cat} only ===")
            sh_raw = yearly_share(sub, top_dyads, leave_one_out=loo_flag)
            sh = sh_raw.copy()
            sh["period"] = pd.cut(sh.index, bins=[1999, 2004, 2008, 2012, 2016, 2021],
                                    labels=["2000-04", "2005-08", "2009-12", "2013-16", "2017-20"])
            period_share = sh.groupby("period", observed=True).mean().round(3)
            col_map = {d: f"{name_for.loc[d, 'state_a']}-{name_for.loc[d, 'state_b']}" for d in period_share.columns}
            period_share = period_share.rename(columns=col_map)
            print(period_share.to_string())

            print(f"\n  Per-dyad trend test ({cat}, {loo_label}):")
            trends = []
            for d in top_dyads:
                res = trend_test(sh_raw[d])
                trends.append({
                    "dyad": d,
                    "label": f"{name_for.loc[d, 'state_a']}-{name_for.loc[d, 'state_b']}",
                    **res,
                })
            td = pd.DataFrame(trends)
            print(td.round(4).to_string(index=False))
            tag = "loo" if loo_flag else "raw"
            td.to_csv(ART / f"share_trends_{cat}_{tag}.csv", index=False)

    # Save the full per-year per-dyad share tables for inspection
    for cat in ["espionage", "coercive"]:
        sub = df[df["category"] == cat]
        cm = sub.groupby(["year", "dyad"]).size().unstack(fill_value=0)
        cm.to_csv(ART / f"yearly_counts_{cat}.csv")
        cm.div(cm.sum(axis=1), axis=0).round(4).to_csv(ART / f"yearly_share_{cat}.csv")


if __name__ == "__main__":
    main()
