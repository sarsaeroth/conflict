"""Drafting step 02: re-run the two published models this project builds on, and check their standard errors.

Mehrl and Escriba-Folch (2024), Table 1: do more personal dictatorships start recruiting foreigners?
Gentil-Fernandes, Morrison and Otto (2024): do leaders at risk of a coup hire mercenaries, when few outsiders hold them to account?
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parents[1]
RAW, ART = HERE / "data" / "raw", HERE / "artifacts"


def since(event: pd.Series) -> list[int]:
    """Years without the event so far, as Stata's btscs counts them: 0 in the first year and in the year after an event."""
    out, n = [], 0
    for e in event.fillna(0):
        out.append(n)
        n = 0 if e else n + 1
    return out


def legions() -> pd.DataFrame:
    d = pd.read_csv(RAW / "dictators_legions" / "legions.tab", sep="\t", low_memory=False).sort_values(["ccode", "year"]).reset_index(drop=True)
    d["intrastate"] = (d.intrastate.fillna(0) >= 1).astype(float)
    d["ln_gdp_pc"], d["ln_pop"] = d.wbgdppc2011est, d.wbpopest  # the source gives both as logarithms already
    d["lnln_gdp_pc"], d["lnln_pop"] = np.log(d.ln_gdp_pc), np.log(d.ln_pop)  # what the published code uses: logged twice
    d["militaryshare"] = d.milper / d.tpop
    before = d.groupby("ccode").foreignlegion.shift().where(d.groupby("ccode").year.diff().eq(1))
    d["fl_onset"] = d.foreignlegion.mask(d.foreignlegion.eq(1) & before.eq(1))
    d["fl_years"] = d.groupby("ccode").foreignlegion.transform(since)
    return d


def logit(d: pd.DataFrame, y: str, x: list[str], clustered: bool = True):
    s = d.dropna(subset=[y, *x])
    m = sm.Logit(s[y].astype(float), sm.add_constant(s[x].astype(float)))
    kw = dict(cov_type="cluster", cov_kwds={"groups": s.ccode.astype(int).to_numpy()}) if clustered else {}
    r = m.fit(disp=0, maxiter=500, method="newton", tol=1e-10, **kw)
    if np.abs(m.score(np.asarray(r.params))).max() > 1e-3:  # the check that matters: is this the top of the likelihood?
        raise RuntimeError(f"{y} on {x}: no maximum found")
    return r


def main() -> None:
    d, rows = legions(), []
    for p in (1, 2, 3):
        d[f"t{p}"] = (d.fl_years / 10) ** p
    time, some = ["t1", "t2", "t3"], ["militaryshare", "lnln_gdp_pc", "lnln_pop"]
    full = some + ["intrastate", "mid_incid", "rivalry"]
    s = d.dropna(subset=["fl_onset", "latent_personalism", *full])
    for n, x, b, se in ((1, [], 1.641, .650), (2, some, 1.893, .647), (3, full, 1.565, .660)):
        m = logit(s, "fl_onset", ["latent_personalism", *x, *time])
        rows.append(("Mehrl and Escriba-Folch, Table 1", f"model {n}", "personalism", b, se, m.params["latent_personalism"], m.bse["latent_personalism"],
                     m.pvalues["latent_personalism"], int(m.nobs), s.ccode.nunique(), int(s.fl_onset.sum())))
        if x:
            m = logit(s, "fl_onset", ["latent_personalism", *(v.replace("lnln", "ln") for v in x), *time])
            rows.append(("Mehrl and Escriba-Folch, Table 1", f"model {n}, income and population logged once", "personalism", np.nan, np.nan, m.params["latent_personalism"],
                         m.bse["latent_personalism"], m.pvalues["latent_personalism"], int(m.nobs), s.ccode.nunique(), int(s.fl_onset.sum())))

    g = pd.read_csv(RAW / "buying_survival" / "full_data.csv")
    g["inter"] = g.qmean1 * g["aa.index"]
    ctl = ["cw.index", "lmilex", "lpop", "ethfrac", "net_oil_exports", "dcaAnyV2"]
    more = ["civilwar", "interstatewar", "recent.coup.pow", "polityRE", "lgdppc"]
    for n, x in (("model 1", ["qmean1", "aa.index", *ctl, *more]), ("model 2", ["qmean1", "aa.index", "inter", *ctl, *more]), ("model 3", ["qmean1", "aa.index", "inter", *ctl])):
        plain, robust = logit(g, "PMC_b", x, False), logit(g, "PMC_b", x)
        for v in ("qmean1", "inter"):
            if v in x:
                for kind, m in (("errors as their code computes them", plain), ("errors clustered by country", robust)):
                    rows.append(("Gentil-Fernandes et al.", f"{n}, {kind}", {"qmean1": "coup risk", "inter": "coup risk x accountability"}[v], np.nan, np.nan,
                                 m.params[v], m.bse[v], m.pvalues[v], int(m.nobs), g.ccode.nunique(), int(g.PMC_b.sum())))
    r = pd.DataFrame(rows, columns=["study", "model", "term", "published_b", "published_se", "b", "se", "p", "n", "countries", "events"])
    ART.mkdir(exist_ok=True)
    r.round(4).to_csv(ART / "replications.csv", index=False)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
