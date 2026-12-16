"""Drafting step 04: which governments hire commercial military actors, at home and in other states' wars (CMAD, 1980-2015).

At home: among country-years with an armed conflict on their own soil, did the government hire one for combat or operational support?
Abroad: which foreign governments appear as paying clients inside other states' civil wars? CMAD covers no conflicts in Europe or China.
A country-year missing from CMAD counts as no hiring found, which is not proof of none.
"""
from __future__ import annotations

from importlib import import_module

import numpy as np
import pandas as pd

three = import_module("03_who_recruits_foreigners")
base, RAW, ART = three.base, three.RAW, three.ART
# Client names that are states, by Correlates of War number; the rest are embassies, blocs or unknown
CLIENTS = {"USA": 2, "CAN": 20, "CUB": 40, "UKG": 200, "IRE": 205, "NTH": 210, "FRN": 220, "SWZ": 225, "GMY": 260, "SWD": 380, "NOR": 385, "DEN": 390,
           "LBR": 450, "SAF": 560, "LIB": 620, "SUD": 625, "KUW": 690, "SAU": 670, "UAE": 696, "JPN": 740, "PAK": 770, "AUL": 900}


def cmad() -> pd.DataFrame:
    c = pd.read_excel(RAW / "cmad" / "Petersohn_et.al_CMA_Dataset_Version2.xlsx", sheet_name="CMA-Dataset")
    c.columns = [str(x).strip() for x in c.columns]
    c = c[c.CMA.ne(0)].rename(columns={"COWCCode": "ccode", "YEAR": "year"})
    return c.assign(ccode=c.ccode.replace(three.TABLE_CODE))


def main() -> None:
    d, _ = three.prepare()
    c = cmad()
    rows = []

    def run(label: str, s: pd.DataFrame, y: str, term: str, others: list[str], histories: bool = False) -> None:
        s = s.dropna(subset=[y, term, *others]).reset_index(drop=True)
        m = base.logit(s, y, [term, *others])
        sd = s[term].std() if s[term].nunique() > 2 else 1
        rows.append((label, term, m.params[term], m.bse[term], m.pvalues[term], three.flip(s, y, term, others), three.swap(s, y, term, others) if histories else np.nan,
                     float(np.exp(m.params[term] * sd)), int(m.nobs), s.ccode.nunique(), int(s[y].sum())))

    # at home
    home = c[c.Clnt.eq(1) & c.Serv.isin([1, 4])].groupby(["ccode", "year"]).size().rename("hired").reset_index()
    h = d[d.year.between(1980, 2015) & d.war_home.eq(1) & ~d.ccode.between(200, 399) & ~d.ccode.isin([710, 850])].merge(home, on=["ccode", "year"], how="left")
    h["hired"] = h.hired.notna().astype(float)
    ctl = ["ln_pop", "ln_gdp_pc", "war_big"]
    run("at home: democracy", h, "hired", "democracy", ctl, True)
    run("at home: coup attempt in the last five years", h, "hired", "coup5", ["democracy", *ctl])
    run("at home: personal rule, among dictatorships", h, "hired", "personalism", ctl, True)
    run("at home: small population (weak state)", h, "hired", "ln_pop", ["democracy", "ln_gdp_pc", "war_big"])
    run("at home: low income (weak state)", h, "hired", "ln_gdp_pc", ["democracy", "ln_pop", "war_big"])
    run("at home: big war", h, "hired", "war_big", ["democracy", "ln_pop", "ln_gdp_pc"])

    # abroad
    f = c[c.Clnt.eq(5)].copy()
    f["client"] = f.ClNa.astype(str).str.strip().map(CLIENTS)
    f = f[f.client.ne(f.ccode)]
    named = f.dropna(subset=["client"])
    sent = named.groupby(["client", "year"]).size().rename("n").reset_index().rename(columns={"client": "ccode"})
    a = d[d.year.between(1980, 2015)].merge(sent, on=["ccode", "year"], how="left")
    a["pays_abroad"] = a.n.notna().astype(float)
    size = ["war_abroad", "ln_pop", "ln_gdp_pc"]
    run("abroad: democracy", a, "pays_abroad", "democracy", size, True)
    run("abroad: democracy, without the United States", a[a.ccode.ne(2)], "pays_abroad", "democracy", size, True)
    run("abroad: has troops in a war elsewhere", a, "pays_abroad", "war_abroad", ["democracy", "ln_pop", "ln_gdp_pc"])
    r = pd.DataFrame(rows, columns=["claim", "term", "b", "se", "p_cluster", "p_flip", "p_swap", "odds_ratio_per_sd_or_yes", "n", "countries", "events"])
    r.round(4).to_csv(ART / "company_tests.csv", index=False)
    print(r.round(3).to_string(index=False))

    dem = d.set_index(["ccode", "year"]).v2x_polyarchy
    named = named.assign(polyarchy=[dem.get((int(k), y), np.nan) for k, y in zip(named.client, named.year)])
    known = named.dropna(subset=["polyarchy"])
    service = {1: "combat", 4: "operational support", 3: "training", 5: "logistics", 7: "guarding", 999: "unknown"}
    s = pd.DataFrame({
        "foreign governments": f.Serv.map(service).fillna("other").value_counts(),
        "home governments": c[c.Clnt.eq(1)].Serv.map(service).fillna("other").value_counts(),
    }).fillna(0).astype(int).rename_axis("service").reset_index()
    s.to_csv(ART / "company_services.csv", index=False)
    print(s.to_string(index=False))
    print(f"\nforeign-government contracts-years: {len(f)}, client state known {len(named)}; paid by a democracy (over 0.5) {known.polyarchy.gt(.5).mean():.1%} of {len(known)}; by the US {named.client.eq(2).mean():.1%}")


if __name__ == "__main__":
    main()
