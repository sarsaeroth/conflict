"""Re-run the visibility-curve and per-dyad share analysis on the unified
incident table. Compare to the DCID-only baseline so we can see what the
extension changes:

  - global incident counts per year (visibility curve, DCID-only vs unified)
  - per-dyad share trends with leave-one-out denominator on the unified data
  - call out dyads where the extension flips the verdict
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
CAT = ROOT / "catalog"
ART = ROOT / "artifacts"
ART.mkdir(parents=True, exist_ok=True)


def trend_test(s: pd.Series) -> dict:
    s = s.dropna()
    if len(s) < 5:
        return {"n_years": len(s), "slope": np.nan, "p_lr": np.nan, "rho": np.nan, "p_sp": np.nan}
    yrs = np.asarray(s.index, dtype=float)
    slope, _, _, p, _ = stats.linregress(yrs, s.values)
    rho, p_sp = stats.spearmanr(yrs, s.values)
    return {"n_years": len(s), "slope": float(slope), "p_lr": float(p),
            "rho": float(rho), "p_sp": float(p_sp)}


def main() -> None:
    df = pd.read_csv(CAT / "incidents_unified.csv").fillna("")
    df["year_first"] = pd.to_numeric(df["year_first"], errors="coerce")
    df = df.dropna(subset=["year_first"])
    df["year_first"] = df["year_first"].astype(int)
    df = df[df["year_first"].between(2000, 2025)].copy()

    print("=== visibility curve: incidents per year by source ===")
    by_yr = df.groupby(["year_first", "source"]).size().unstack(fill_value=0)
    by_yr["total"] = by_yr.sum(axis=1)
    print(by_yr.to_string())
    print()
    yrs = by_yr.index.values.astype(float)
    print("  trend (linear regression on annual counts):")
    for col in by_yr.columns:
        if col == "total" or (by_yr[col] > 0).any():
            slope, _, _, p, _ = stats.linregress(yrs, by_yr[col].values)
            print(f"    {col:>10}  slope = {slope:+.2f}/yr  p = {p:.4g}")
    print()

    # Per-(directed dyad)-year shares on the unified data. Use leave-one-out.
    df["dyad"] = df["dyad_directed"]
    counts = df.groupby(["year_first", "dyad"]).size().unstack(fill_value=0)
    global_n = counts.sum(axis=1)
    others = counts.rsub(global_n, axis=0)
    share = counts.div(others.replace(0, np.nan), axis=0)

    top_dyads = (
        df["dyad"].value_counts()
        .loc[lambda s: ~s.index.isin(["ZZ->ZZ", "->", "ZZ->TARGET_UNKNOWN"])]
        .head(10).index.tolist()
    )
    print("=== top 10 directed dyads in unified data ===")
    for d in top_dyads:
        print(f"  {d}: {df['dyad'].eq(d).sum()} incidents")
    print()

    print("=== per-dyad share trends (LOO, unified data) ===")
    rows = []
    for d in top_dyads:
        if d not in share.columns:
            continue
        res = trend_test(share[d])
        rows.append({"dyad": d, **res})
    td = pd.DataFrame(rows)
    print(td.round(4).to_string(index=False))
    td.to_csv(ART / "unified_dyad_trends.csv", index=False)
    print()

    # Compare to DCID-only: for each dyad, recompute trend using only DCID rows
    dcid_only = df[df["source"] == "DCID"].copy()
    dc_counts = dcid_only.groupby(["year_first", "dyad"]).size().unstack(fill_value=0)
    dc_global = dc_counts.sum(axis=1)
    dc_others = dc_counts.rsub(dc_global, axis=0)
    dc_share = dc_counts.div(dc_others.replace(0, np.nan), axis=0)

    print("=== flip-check: dyads where the extension materially changes the trend ===")
    flip_rows = []
    for d in top_dyads:
        if d not in dc_share.columns or d not in share.columns:
            continue
        dcid_t = trend_test(dc_share[d])
        unified_t = trend_test(share[d])
        flip_rows.append({
            "dyad": d,
            "dcid_rho": dcid_t["rho"], "dcid_p": dcid_t["p_sp"],
            "uni_rho": unified_t["rho"], "uni_p": unified_t["p_sp"],
        })
    fr = pd.DataFrame(flip_rows).round(4)
    print(fr.to_string(index=False))
    fr.to_csv(ART / "unified_vs_dcid_flips.csv", index=False)


if __name__ == "__main__":
    main()
