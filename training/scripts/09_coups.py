"""Training step 09: does US training raise the risk of a coup? (design in conflict-zdj.9.8)

K1 repeats Savage and Caverley's pooled result on their file. K2 asks the same within countries. K3 uses all programmes, 1999-2018, and the Powell and Thyne coup list.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
THEIRS = "lgdplag + affinitylag + milalag + milper_spendinglag + milpernmclag + hmoillag + cprooflag + civilwarlag + growlag + bmrlag + bmrdurlag + terrordlag + odalag + eprlag + cw + p911"
FEW = "lgdplag + growlag + civilwarlag + bmrlag"


def clustered(formula: str, d: pd.DataFrame, logit: bool = False):
    used = [c for c in d.columns if c in formula.replace("C(", " ").replace(")", " ").replace("+", " ").replace("~", " ").split()]
    k = d.dropna(subset=used)
    fit = (smf.logit if logit else smf.ols)(formula, k)
    return (fit.fit(disp=0, cov_type="cluster", cov_kwds={"groups": k.ccode.to_numpy()}) if logit else fit.fit(cov_type="cluster", cov_kwds={"groups": k.ccode.to_numpy()})), k


def row(label: str, m, k: pd.DataFrame, x: str, y: str, note: str = "") -> tuple:
    return (label, m.params[x], m.bse[x], m.pvalues[x], int(m.nobs), k.ccode.nunique(), int(k[y].sum()), note)


def main() -> None:
    s = pd.read_csv(ROOT / "data/raw/imet_1970_2009/imet.csv", low_memory=False).sort_values(["ccode", "year"])
    s["mspell2"], s["mspell3"] = s.mspell ** 2, s.mspell ** 3
    s["officers_next_year"] = s.groupby("ccode").lnnumlag.shift(-2)
    rows = []
    m, k = clustered(f"mcoupsep ~ stulag + {THEIRS} + mspell + mspell2 + mspell3", s, logit=True)
    rows.append(row("K1 pooled logit, any IMET students the year before (their model, complete rows)", m, k, "stulag", "mcoupsep", f"odds ratio {np.exp(m.params['stulag']):.2f}"))
    m, k = clustered(f"mcoupsep ~ lnnumlag + {THEIRS} + mspell + mspell2 + mspell3", s, logit=True)
    rows.append(row("pooled logit, log IMET students the year before", m, k, "lnnumlag", "mcoupsep"))
    m, k = clustered(f"mcoupsep ~ lnnumlag + {FEW} + C(ccode) + C(year)", s)
    rows.append(row("K2 within country, log IMET students the year before", m, k, "lnnumlag", "mcoupsep", f"attempts per country-year {k.mcoupsep.mean():.3f}"))
    m, k = clustered(f"mcoupsep ~ stulag + {FEW} + C(ccode) + C(year)", s)
    rows.append(row("within country, any IMET students the year before", m, k, "stulag", "mcoupsep"))
    m, k = clustered(f"mcoupsep ~ lnnumlag + {FEW} + C(year)", s)
    rows.append(row("same rows and controls as K2 without country effects", m, k, "lnnumlag", "mcoupsep"))
    m, k = clustered(f"mcsuc ~ lnnumlag + {FEW} + C(ccode) + C(year)", s.assign(mcsuc=s.mcsuc.fillna(0)))
    rows.append(row("within country, successful military-backed coups", m, k, "lnnumlag", "mcsuc"))
    m, k = clustered(f"mcoupsep ~ officers_next_year + lnnumlag + {FEW} + C(ccode) + C(year)", s)
    rows.append(row("within country, IMET students the year AFTER (check; aid is suspended after coups)", m, k, "officers_next_year", "mcoupsep"))

    # Added after the results. Aid is suspended after a coup, and a new ruler is seldom overthrown at once: within a country that alone would make
    # years with training look riskier than the quiet, untrained years after a coup. So: hold the time since the last attempt fixed, and drop the five years after one.
    m, k = clustered(f"mcoupsep ~ lnnumlag + {FEW} + mspell + mspell2 + mspell3 + C(ccode) + C(year)", s)
    rows.append(row("K2 with time since the last attempt held fixed (added after results)", m, k, "lnnumlag", "mcoupsep"))
    m, k = clustered(f"mcoupsep ~ lnnumlag + {FEW} + C(ccode) + C(year)", s[s.mspell > 5])
    rows.append(row("K2 without the five years after an attempt (added after results)", m, k, "lnnumlag", "mcoupsep"))
    m, k = clustered(f"mcoupsep ~ stulag + {FEW} + C(ccode) + C(year)", s[s.mspell > 5])
    rows.append(row("any IMET students, without the five years after an attempt (added after results)", m, k, "stulag", "mcoupsep", f"attempts per country-year {k.mcoupsep.mean():.3f}"))

    c = pd.read_csv(ROOT / "data/raw/coups/powell_thyne_coups_final.txt", sep="\t")
    attempts = c.groupby(["ccode", "year"]).agg(attempt=("coup", "size"), success=("coup", lambda v: int((v == 2).any()))).reset_index()
    t = pd.read_stata(ROOT / "data/raw/train_the_world/traintheworld.tab")
    t = t[t.year.between(1999, 2018) & t.NATOAndOthers.eq(0) & t.regforce.eq(1) & t.iraqaf.eq(0)].dropna(subset=["log_trainees"])
    t = t.assign(ccode=t.ccode.astype(int), year=t.year.astype(int), regime=t.v2x_regime.astype(str).map({"Closed Autocracy": 0, "Electoral Autocracy": 1, "Electoral Democracy": 2, "Liberal Democracy": 3}))
    nxt = attempts.assign(year=attempts.year - 1).rename(columns={"attempt": "attempt_next", "success": "success_next"})
    t = t.merge(nxt, on=["ccode", "year"], how="left").merge(attempts, on=["ccode", "year"], how="left")
    for col in ("attempt_next", "success_next", "attempt", "success"):
        t[col] = t[col].fillna(0).clip(upper=1)
    t["trainees_next_year"] = t.sort_values(["ccode", "year"]).groupby("ccode").log_trainees.shift(-1)
    m, k = clustered("attempt_next ~ log_trainees + log_wb_pop + C(ccode) + C(year)", t)
    rows.append(row("K3 all programmes 1999-2018, within country, any coup attempt the next year", m, k, "log_trainees", "attempt_next", f"attempts per country-year {k.attempt_next.mean():.3f}"))
    m, k = clustered("attempt_next ~ log_trainees + log_wb_pop + regime + rebels_combined + C(year)", t)
    rows.append(row("all programmes, pooled with population, regime, civil conflict", m, k, "log_trainees", "attempt_next"))
    m, k = clustered("success_next ~ log_trainees + log_wb_pop + C(ccode) + C(year)", t)
    rows.append(row("all programmes, within country, successful coups", m, k, "log_trainees", "success_next"))
    m, k = clustered("attempt ~ trainees_next_year + log_trainees + log_wb_pop + C(ccode) + C(year)", t)
    rows.append(row("all programmes, trainees the year AFTER a coup attempt (check)", m, k, "trainees_next_year", "attempt"))

    since = []
    years = c.groupby("ccode").year.apply(sorted).to_dict()
    for cc, y in zip(t.ccode, t.year):
        before = [v for v in years.get(cc, []) if v <= y]
        since.append(y - before[-1] if before else 99)
    t["since"] = since
    m, k = clustered("attempt_next ~ log_trainees + log_wb_pop + C(ccode) + C(year)", t[t.since > 5])
    rows.append(row("K3 without the five years after an attempt (added after results)", m, k, "log_trainees", "attempt_next", f"attempts per country-year {k.attempt_next.mean():.3f}"))
    r = pd.DataFrame(rows, columns=["test", "b", "se", "p", "country_years", "countries", "coups", "note"])
    head = r[r.test.str.startswith("K2 within country") | r.test.str.startswith("K3 all programmes")].index
    r.loc[head, "p_holm"] = multipletests(r.loc[head, "p"], method="holm")[1]
    r.round(5).to_csv(ART / "coup_tests.csv", index=False)
    pd.set_option("display.width", 260, "display.max_colwidth", 90)
    print(r.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
