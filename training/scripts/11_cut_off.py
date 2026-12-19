"""Training step 11: what follows when US officer training is cut off? (design in conflict-zdj.9.10)

A. The American Servicemembers' Protection Act ended officer training from July 2003 for twelve Latin American and Caribbean states that would not sign an
   agreement shielding Americans from the International Criminal Court (CRS report RL33337). Compared with the rest of the region, 2004-2008 against 1999-2003.
B. Every cut-off in the IMET file, 1970-2009: students in each of three years, then none for three.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
REPO, ART = ROOT.parent, ROOT / "artifacts"
N_PERM = 10_000
CUT = ["BRB", "BOL", "BRA", "CRI", "ECU", "MEX", "PRY", "PER", "VCT", "TTO", "URY", "VEN"]  # CRS RL33337, 22 March 2007, table 1
WINDOWS = {"before": (1999, 2003), "after": (2004, 2008), "earlier": (1994, 1998)}


def window_means(d: pd.DataFrame, cols: list[str], share_of: str | None = None) -> pd.DataFrame:
    """One row per country: each column's mean in each window (or, with share_of, the window's sum over the sum of share_of)."""
    out = {}
    for w, (a, b) in WINDOWS.items():
        k = d[d.year.between(a, b)].groupby("iso3")
        for c in cols:
            if share_of:
                total = k[share_of].sum()
                out[f"{c}_{w}"] = (k[c].sum() / total).where(total > 0)
            else:
                out[f"{c}_{w}"] = k[c].mean().where(k[c].count() >= 3)
    return pd.DataFrame(out)


def aspa(t: pd.DataFrame, col: str, label: str, rng: np.random.Generator) -> list[tuple]:
    rows = []
    for name, start, end in (("2004-2008 against 1999-2003", "before", "after"), ("1999-2003 against 1994-1998 (check)", "earlier", "before")):
        k = t.assign(change=t[f"{col}_{end}"] - t[f"{col}_{start}"], level=t[f"{col}_{start}"]).dropna(subset=["change", "level"])
        m = smf.ols("change ~ cut + level", k).fit()
        # shuffle the cut label among the region's states, with the level taken out of both sides first
        x = np.column_stack([np.ones(len(k)), k.level])
        res = lambda v: v - x @ np.linalg.lstsq(x, v, rcond=None)[0]
        y, c = res(k.change.to_numpy()), k.cut.to_numpy(float)
        draws = np.array([rng.permutation(c) for _ in range(N_PERM)])
        r = draws - (draws @ x) @ np.linalg.inv(x.T @ x) @ x.T
        null = (r @ y) / (r * r).sum(axis=1)
        p = (1 + (np.abs(null) >= abs(m.params["cut"]) - 1e-12).sum()) / (N_PERM + 1)
        rows.append((label, name, m.params["cut"], m.bse["cut"], p, int(k.cut.sum()), int((1 - k.cut).sum()), k.change[k.cut.eq(1)].mean(), k.change[k.cut.eq(0)].mean(), 2.8 * m.bse["cut"]))
    return rows


def main() -> None:
    codes = __import__("02_panel").codes()
    arms = __import__("08_arms_after_training").deliveries()
    arms["rival"] = arms.russia + arms.china
    votes = pd.read_csv(REPO / "trade/data/processed/influence_panel.csv", usecols=["iso3", "year", "vote_distance_us"]).rename(columns={"vote_distance_us": "vote_distance"}).dropna()
    imet = pd.read_csv(ROOT / "data/raw/imet_1970_2009/imet.csv", usecols=["ccode", "year", "numberstudents"], low_memory=False).sort_values(["ccode", "year"])
    imet["iso3"] = imet.ccode.map(codes)
    rng = np.random.default_rng(2026)

    # A. the 2003 cut in Latin America and the Caribbean
    region = sorted({codes[c] for c in imet.ccode.unique() if 31 <= c <= 165 and c != 40 and c in codes})
    t = pd.concat([window_means(votes, ["vote_distance"]), window_means(arms, ["us", "rival"], share_of="all")], axis=1).reindex(region)
    t["cut"] = [int(c in CUT) for c in t.index]
    students = imet[imet.iso3.isin(region)].assign(cut=lambda x: x.iso3.isin(CUT)).groupby(["year", "cut"]).numberstudents.sum().unstack().rename(columns={True: "cut_states", False: "rest_of_region"})
    students.loc[1995:2009].to_csv(ART / "cut_off_students_by_year.csv")
    print(students.loc[1999:2009].T.to_string())
    by_year = votes[votes.iso3.isin(region) & votes.year.between(1994, 2010)].assign(cut=lambda x: x.iso3.isin(CUT)).groupby(["year", "cut"]).vote_distance.mean().unstack().rename(columns={True: "cut_states", False: "rest_of_region"})
    by_year.round(4).to_csv(ART / "cut_off_votes_by_year.csv")
    rows = aspa(t, "vote_distance", "C1 UN vote distance from the US", rng) + aspa(t, "us", "C2 US share of arms imports", rng) + aspa(t, "rival", "C3 Russian plus Chinese share of arms imports", rng)
    a = pd.DataFrame(rows, columns=["test", "window", "b", "se", "p", "cut_states", "other_states", "mean_change_cut", "mean_change_other", "smallest_detectable"])

    # B. every cut-off, 1970-2009
    g = imet.groupby("ccode").numberstudents
    had = (imet.numberstudents > 0)
    run = had.groupby(imet.ccode).shift(1) & had.groupby(imet.ccode).shift(2) & had.groupby(imet.ccode).shift(3)
    none = ~had & ~had.groupby(imet.ccode).shift(-1, fill_value=True) & ~had.groupby(imet.ccode).shift(-2, fill_value=True)
    known = g.shift(-2).notna() & g.shift(3).notna()
    d = imet[run.fillna(False).astype(bool) & known].assign(cut=none.astype(int))
    c = pd.read_csv(ROOT / "data/raw/coups/powell_thyne_coups_final.txt", sep="\t")
    coup_years = set(zip(c.ccode, c.year))
    d["coup_near"] = [int(any((cc, y - j) in coup_years for j in range(3))) for cc, y in zip(d.ccode, d.year)]
    v = votes.set_index(["iso3", "year"]).vote_distance
    s = __import__("08_arms_after_training").shares(arms.drop(columns="rival")).set_index(["iso3", "year"])
    key = lambda shift: pd.MultiIndex.from_arrays([d.iso3, d.year + shift])
    d["v_level"], d["v_after"], d["v_before"] = v.reindex(key(-1)).to_numpy(), v.reindex(key(4)).to_numpy(), v.reindex(key(-6)).to_numpy()
    d["a_level"], d["a_after"], d["a_before"] = s.us_now.reindex(key(-1)).to_numpy(), s.us_next.reindex(key(-1)).to_numpy(), s.us_before.reindex(key(-1)).to_numpy()
    rows = []
    for label, pre in (("C4 UN vote distance from the US", "v"), ("C5 US share of arms imports", "a")):
        for name, k in (("after the cut-off", d.assign(change=d[f"{pre}_after"] - d[f"{pre}_level"], level=d[f"{pre}_level"])),
                        ("before the cut-off (check)", d.assign(change=d[f"{pre}_level"] - d[f"{pre}_before"], level=d[f"{pre}_before"])),
                        ("after, cut-offs with no coup attempt nearby", d[~(d.cut.eq(1) & d.coup_near.eq(1))].assign(change=lambda x: x[f"{pre}_after"] - x[f"{pre}_level"], level=lambda x: x[f"{pre}_level"])),
                        ("after, cut-offs with a coup attempt nearby", d[~(d.cut.eq(1) & d.coup_near.eq(0))].assign(change=lambda x: x[f"{pre}_after"] - x[f"{pre}_level"], level=lambda x: x[f"{pre}_level"]))):
            k = k.dropna(subset=["change", "level", "iso3"])
            m = smf.ols("change ~ cut + level + C(iso3) + C(year)", k).fit(cov_type="cluster", cov_kwds={"groups": k.iso3.astype("category").cat.codes.to_numpy()})
            rows.append((label, name, m.params["cut"], m.bse["cut"], m.pvalues["cut"], int(k.cut.sum()), int(m.nobs), k.iso3.nunique()))
    b = pd.DataFrame(rows, columns=["test", "window", "b", "se", "p", "cut_offs", "n", "countries"])

    main_rows = pd.concat([a[a.window.eq("2004-2008 against 1999-2003")].p, b[b.window.eq("after the cut-off")].p])
    holm = multipletests(main_rows, method="holm")[1]
    a.loc[a.window.eq("2004-2008 against 1999-2003"), "p_holm"] = holm[:3]
    b.loc[b.window.eq("after the cut-off"), "p_holm"] = holm[3:]
    a.round(4).to_csv(ART / "cut_off_aspa_tests.csv", index=False)
    b.round(4).to_csv(ART / "cut_off_all_tests.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(a.round(4).to_string(index=False))
    print(b.round(4).to_string(index=False))
    print("cut-offs by decade:", d[d.cut.eq(1)].groupby(d.year // 10 * 10).size().to_dict(), "| with a coup attempt nearby:", int(d[d.cut.eq(1)].coup_near.sum()))


if __name__ == "__main__":
    main()
