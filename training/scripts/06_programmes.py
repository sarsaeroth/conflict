"""Training step 06: is training followed by closer UN voting with the United States where officers are educated in the US, as against drilled at home? (design in conflict-zdj.9.6)

Change in UN voting distance from the US over the next five years on trainees, with country, year and the starting distance held fixed.
IMET officers 1970-2009 (Savage and Caverley's file); 1999-2016 by place of training and by a programme's stated aims (IMTAD-USA).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
REPO, ART = ROOT.parent, ROOT / "artifacts"
NORMS = ["obj_HR", "obj_civmil", "obj_democ", "obj_governance"]


def z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std()


def change(d: pd.DataFrame, ahead: bool) -> pd.Series:
    g = d.groupby("iso3")
    there = g.year.shift(-5).eq(d.year + 5) if ahead else g.year.shift(5).eq(d.year - 5)
    return ((g.vote_distance.shift(-5) - d.vote_distance) if ahead else (d.vote_distance - g.vote_distance.shift(5))).where(there)


def test(d: pd.DataFrame, xs: list[str], label: str) -> list[tuple]:
    out = []
    d = d.sort_values(["iso3", "year"]).reset_index(drop=True)
    scale = d.vote_distance.std()
    for ahead in (True, False):
        start = d.vote_distance if ahead else d.groupby("iso3").vote_distance.shift(5)  # the distance at the start of the window
        k = d.assign(change=change(d, ahead) / scale, level=start / scale).dropna(subset=["change", "level", *xs])
        for x in xs:
            k[x] = z(k[x])
        m = smf.ols("change ~ " + " + ".join(xs) + " + level + C(iso3) + C(year)", k).fit(cov_type="cluster", cov_kwds={"groups": k.iso3.astype("category").cat.codes.to_numpy()})
        for x in xs:
            out.append((label, x, "next five years" if ahead else "five years before (check)", m.params[x], m.bse[x], m.pvalues[x], int(m.nobs), k.iso3.nunique()))
    return out


def main() -> None:
    codes = __import__("02_panel").codes()
    rival = __import__("05_attacked").rival
    votes = pd.read_csv(REPO / "trade/data/processed/influence_panel.csv", usecols=["iso3", "year", "vote_distance_us"]).rename(columns={"vote_distance_us": "vote_distance"}).dropna()

    s = pd.read_csv(ROOT / "data/raw/imet_1970_2009/imet.csv", usecols=["ccode", "year", "numberstudents"], low_memory=False)
    s = s[[not rival(c, y) and not (c in (645, 700) and y >= 2002) for c, y in zip(s.ccode, s.year)]]
    s = s.assign(iso3=s.ccode.map(codes), imet_officers=np.log1p(s.numberstudents)).merge(votes, on=["iso3", "year"])
    rows = test(s, ["imet_officers"], "M1 IMET officers, 1970-2009")
    rows += test(s[s.year < 1990], ["imet_officers"], "IMET officers, 1970-1989") + test(s[s.year >= 1990], ["imet_officers"], "IMET officers, 1990-2009")

    frame = pd.read_stata(ROOT / "data/raw/train_the_world/traintheworld.tab")
    frame = frame[frame.year.between(1999, 2016) & frame.NATOAndOthers.eq(0) & frame.regforce.eq(1) & frame.iraqaf.eq(0) & frame.threat.eq(0)][["ccode", "year"]].astype(int)
    p = pd.read_stata(ROOT / "data/raw/imtad/imtad_program_country_year.dta", convert_categoricals=False)
    p = p.dropna(subset=["ccode", "year"])  # rows for regional programmes with no single recipient
    p = p.assign(ccode=p.ccode.astype(int), year=p.year.astype(int), n=p.missTrainees.fillna(0))
    p["place"] = np.select([p.locTrainUSA.eq(1) & p.locTrainHome.ne(1), p.locTrainHome.eq(1) & p.locTrainUSA.ne(1)], ["in_us", "at_home"], "mixed_or_unknown")
    p["aim"] = np.where(p[NORMS].fillna(0).max(axis=1).eq(1), "norms_aim", "no_norms_aim")
    shares = pd.concat([p.groupby("place").n.sum(), p.groupby("aim").n.sum(), p[p.missAcronym.eq("IMET")].groupby("missAcronym").n.sum()]).rename("trainees").reset_index().rename(columns={"index": "group"})
    shares["share"] = (shares.trainees / p.n.sum()).round(3)
    shares.to_csv(ART / "programme_shares.csv", index=False)
    d = frame.copy()
    for col in ("place", "aim"):
        w = p.pivot_table(index=["ccode", "year"], columns=col, values="n", aggfunc="sum").reset_index()
        d = d.merge(w, on=["ccode", "year"], how="left")
    kinds = ["in_us", "at_home", "mixed_or_unknown", "norms_aim", "no_norms_aim"]
    d[kinds] = np.log1p(d[kinds].fillna(0))
    d = d.assign(iso3=d.ccode.map(codes)).merge(votes, on=["iso3", "year"])
    rows += test(d, ["in_us", "at_home", "mixed_or_unknown"], "M2 by place of training, 1999-2016") + test(d, ["norms_aim", "no_norms_aim"], "M3 by programme aim, 1999-2016")

    t = pd.DataFrame(rows, columns=["test", "trainees", "window", "b", "se", "p", "country_years", "countries"])
    head = t[t.window.eq("next five years") & ((t.test.str.startswith("M1")) | (t.trainees.isin(["in_us", "norms_aim"])))].index
    t.loc[head, "p_holm"] = multipletests(t.loc[head, "p"], method="holm")[1]
    t.round(4).to_csv(ART / "programme_tests.csv", index=False)
    pd.set_option("display.width", 250)
    print(shares.to_string(index=False), "\n")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
