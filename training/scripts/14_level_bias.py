"""Training step 14: is 'what follows' an artefact of holding the starting level fixed beside country effects? (planned in conflict-ezz.1)

A regression of a five-year change on trainees, with the starting level and country effects both held fixed, is biased in short panels (Nickell 1981;
Judson and Owen 1996), and the error can pass to the trainee coefficient. Four checks on the arms results (R1-R3) and the votes result (M1).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
REPO, ART = ROOT.parent, ROOT / "artifacts"
N_SIM = 200


def fit(formula: str, k: pd.DataFrame):
    return smf.ols(formula, k).fit(cov_type="cluster", cov_kwds={"groups": k.iso3.astype("category").cat.codes.to_numpy()})


def frames() -> dict[str, pd.DataFrame]:
    codes = __import__("02_panel").codes()
    rival = __import__("05_attacked").rival
    eight = __import__("08_arms_after_training")
    s = eight.shares(eight.deliveries())
    i = pd.read_csv(ROOT / "data/raw/imet_1970_2009/imet.csv", usecols=["ccode", "year", "numberstudents"], low_memory=False)
    i = i[[not rival(c, y) and not (c in (645, 700) and y >= 2002) for c, y in zip(i.ccode, i.year)]]
    i = i.assign(iso3=i.ccode.map(codes), x=np.log1p(i.numberstudents)).dropna(subset=["iso3"]).merge(s, on=["iso3", "year"], how="left")
    out = {}
    for label, col in (("R1 IMET officers: US share of arms", "us"), ("R3 IMET officers: Soviet or Russian share of arms", "russia")):
        out[label] = i.assign(change=i[f"{col}_next"] - i[f"{col}_now"], level=i[f"{col}_now"])[["iso3", "year", "x", "change", "level"]].dropna()
    t = pd.read_stata(ROOT / "data/raw/train_the_world/traintheworld.tab")
    t = t[t.year.between(1999, 2018) & t.NATOAndOthers.eq(0) & t.regforce.eq(1) & t.iraqaf.eq(0) & t.threat.eq(0)].dropna(subset=["log_trainees"])
    t = t.assign(iso3=t.ccode.astype(int).map(codes), year=t.year.astype(int), x=t.log_trainees).merge(s, on=["iso3", "year"], how="left")
    out["R2 all trainees 1999-2018: US share of arms"] = t.assign(change=t.us_next - t.us_now, level=t.us_now)[["iso3", "year", "x", "change", "level"]].dropna()
    v = pd.read_csv(REPO / "trade/data/processed/influence_panel.csv", usecols=["iso3", "year", "vote_distance_us"]).dropna().set_index(["iso3", "year"]).vote_distance_us
    scale = v.std()
    m = i[["iso3", "year", "x"]].copy()
    m["level"] = v.reindex(pd.MultiIndex.from_arrays([m.iso3, m.year])).to_numpy() / scale
    m["change"] = v.reindex(pd.MultiIndex.from_arrays([m.iso3, m.year + 5])).to_numpy() / scale - m.level
    out["M1 IMET officers: UN vote distance"] = m.dropna()
    return {k: d.assign(x=(d.x - d.x.mean()) / d.x.std()) for k, d in out.items()}


def leak(k: pd.DataFrame, rho: float, rng: np.random.Generator) -> float:
    """Mean estimate on made-up data with no effect: outcome persistent at rho, trainees tied to the level as strongly as observed inside countries."""
    inside = k.assign(xd=k.x - k.groupby("iso3").x.transform("mean"), ld=k.level - k.groupby("iso3")["level"].transform("mean"))
    r, sd_in, sd_between = np.corrcoef(inside.xd, inside.ld)[0, 1], inside.ld.std(), k.groupby("iso3")["level"].mean().std()
    years = np.arange(k.year.min() - 4, k.year.max() + 6)
    est = []
    for _ in range(N_SIM):
        parts = []
        for c, g in k.groupby("iso3"):
            u = np.zeros(len(years))
            e = rng.normal(0, 1, len(years))
            u[0] = e[0]
            for j in range(1, len(years)):
                u[j] = rho * u[j - 1] + np.sqrt(1 - rho ** 2) * e[j]
            s = pd.Series(rng.normal(0, sd_between) + u, index=years)
            now = s.rolling(5).mean()
            nxt = now.shift(-5)
            d = pd.DataFrame({"iso3": c, "year": g.year.to_numpy()})
            d["level"], d["change"] = now.reindex(d.year).to_numpy(), (nxt - now).reindex(d.year).to_numpy()
            parts.append(d)
        d = pd.concat(parts)
        ld = d.level - d.groupby("iso3")["level"].transform("mean")
        d["level"], d["change"] = d.level * sd_in / ld.std(), d.change * sd_in / ld.std()
        z = (ld / ld.std()).to_numpy()
        d["x"] = r * z + np.sqrt(1 - r ** 2) * rng.normal(0, 1, len(d))
        d["x"] = d.x / d.x.std() * inside.xd.std()
        yd, xd, ldd = [d[c] - d.groupby("iso3")[c].transform("mean") - d.groupby("year")[c].transform("mean") + d[c].mean() for c in ("change", "x", "level")]
        b = np.linalg.lstsq(np.column_stack([xd, ldd]), yd, rcond=None)[0]
        est.append(b[0])
    return float(np.mean(est))


def main() -> None:
    rng = np.random.default_rng(2026)
    rows = []
    for label, k in frames().items():
        designed = fit("change ~ x + level + C(iso3) + C(year)", k)
        rows.append((label, "as designed: level, country and year fixed", designed.params["x"], designed.bse["x"], designed.pvalues["x"], int(designed.nobs)))
        for name, formula in (("bracket: country and year fixed, no level", "change ~ x + C(iso3) + C(year)"), ("bracket: level and year fixed, no country effects", "change ~ x + level + C(year)")):
            m = fit(formula, k)
            rows.append((label, name, m.params["x"], m.bse["x"], m.pvalues["x"], int(m.nobs)))
        apart = k[(k.year - k.year.min()) % 5 == 4]
        m = fit("change ~ x + level + C(iso3) + C(year)", apart)
        rows.append((label, "one window per five years, no overlap", m.params["x"], m.bse["x"], m.pvalues["x"], int(m.nobs)))
        middle = (k.year.min() + k.year.max()) // 2
        halves = [fit("change ~ x + level + C(iso3) + C(year)", part).params["x"] for part in (k[k.year <= middle], k[k.year > middle])]
        rows.append((label, "split-panel jackknife (corrected estimate)", 2 * designed.params["x"] - np.mean(halves), np.nan, np.nan, int(designed.nobs)))
        for rho in (0.0, 0.5, 0.8):
            rows.append((label, f"made-up data with no effect, persistence {rho}: mean estimate (the leak)", leak(k, rho, rng), np.nan, np.nan, int(designed.nobs)))
    r = pd.DataFrame(rows, columns=["test", "check", "b", "se", "p", "n"])
    r.round(4).to_csv(ART / "level_bias_checks.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 90)
    print(r.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
