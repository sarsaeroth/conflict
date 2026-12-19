"""Training step 13: training beside the other instruments of US security support (designs in conflict-zdj.9.12 and conflict-zdj.9.13).

Officers trained, arms delivered, troops stationed, exercises held and defence pacts, 1980-2009. Which is followed by closer UN voting,
and do they stand in for one another or come together?
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
REPO, ART = ROOT.parent, ROOT / "artifacts"
TOOLS = ["officers", "arms", "troops", "exercises", "pact"]
EXERCISE_NAMES = {"United Kingdom": "GBR", "South Korea": "KOR", "Russia": "RUS", "Czech Republic": "CZE", "Macedonia": "MKD", "Bosnia and Herzegovina": "BIH", "UAE": "ARE",
                  "United Arab Emirates": "ARE", "Ivory Coast": "CIV", "Democratic Republic of the Congo": "COD", "Republic of the Congo": "COG", "East Timor": "TLS", "Vietnam": "VNM",
                  "Turkey": "TUR", "Brunei": "BRN", "Trinidad and Tobago": "TTO", "Antigua and Barbuda": "ATG", "Dominican Republic": "DOM", "Philippines": "PHL", "Netherlands": "NLD",
                  "Bahamas": "BHS", "Gambia": "GMB", "Cape Verde": "CPV", "Swaziland": "SWZ", "Burma": "MMR", "Myanmar": "MMR", "Kyrgyzstan": "KGZ", "Laos": "LAO", "Moldova": "MDA",
                  "Tanzania": "TZA", "Syria": "SYR", "Iran": "IRN", "Bolivia": "BOL", "Venezuela": "VEN", "Serbia": "SRB", "Montenegro": "MNE", "Taiwan": "TWN", "Germany": "DEU",
                  "West Germany": "DEU", "Yemen": "YEM", "Sudan": "SDN", "Ethiopia": "ETH", "Libya": "LBY", "St. Kitts and Nevis": "KNA", "St. Lucia": "LCA", "St. Vincent and the Grenadines": "VCT",
                  "Federal Republic of Germany": "DEU", "Antigua & Barbuda": "ATG", "St. Kitts & Nevis": "KNA", "St. Vincent & Grenadines": "VCT", "Trinidad & Tobago": "TTO",
                  "Bosnia & Herzegovina": "BIH", "São Tomé & Príncipe": "STP", "Congo - Kinshasa": "COD", "Congo - Brazzaville": "COG", "Côte d’Ivoire": "CIV", "st. christopher": "KNA"}


def z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std()


def clustered(formula: str, k: pd.DataFrame):
    return smf.ols(formula, k).fit(cov_type="cluster", cov_kwds={"groups": k.iso3.astype("category").cat.codes.to_numpy()})


def panel() -> pd.DataFrame:
    codes = __import__("02_panel").codes()
    rival = __import__("05_attacked").rival
    eight = __import__("08_arms_after_training")
    d = pd.read_csv(ROOT / "data/raw/imet_1970_2009/imet.csv", usecols=["ccode", "year", "numberstudents", "bmr"], low_memory=False)
    d = d[[not rival(c, y) and not (c in (645, 700) and y >= 2002) for c, y in zip(d.ccode, d.year)]]
    d = d.assign(iso3=d.ccode.map(codes), officers=np.log1p(d.numberstudents)).dropna(subset=["iso3"])

    a = eight.deliveries()
    grid = pd.MultiIndex.from_product([sorted(a.iso3.unique()), range(1950, 2025)], names=["iso3", "year"])
    a = a.set_index(["iso3", "year"]).reindex(grid, fill_value=0).reset_index()
    five = a.groupby("iso3")[["all", "us", "russia"]].transform(lambda s: s.rolling(5).sum())
    a = a.assign(arms=np.log1p(five.us), russian_share=(five.russia / five["all"]).where(five["all"] > 0).clip(0, 1))[["iso3", "year", "arms", "russian_share"]]
    d = d.merge(a, on=["iso3", "year"], how="left")
    d["arms"] = d.arms.fillna(0)  # a state SIPRI never lists received no major weapons

    t = pd.read_csv(ROOT / "data/raw/us_presence/troopdata-rebuild-country-year.csv", usecols=["ccode", "year", "troops_ad"], low_memory=False)
    d = d.merge(t.groupby(["ccode", "year"], as_index=False).troops_ad.sum(), on=["ccode", "year"], how="left")
    d["troops"] = np.log1p(d.troops_ad.clip(lower=0))

    m = pd.read_csv(ROOT / "data/raw/us_presence/mme_v7.csv", low_memory=False)
    states = [c for c in m.columns if c.startswith("State")]
    m = m[m[states].apply(lambda s: s.astype(str).str.strip()).eq("United States").any(axis=1)]
    long = m.melt(id_vars=["MMEID", "s.year"], value_vars=states, value_name="country").dropna(subset=["country"])
    long = long.assign(country=long.country.astype(str).str.strip(), year=pd.to_numeric(long["s.year"], errors="coerce")).dropna(subset=["year"])
    c = pd.read_csv(REPO / "trade/data/raw/cepii_gravity/unpacked/Countries_V202211.csv")
    iso = dict(zip(c.country, c.iso3)) | eight.NAMES | EXERCISE_NAMES
    long["iso3"] = long.country.map(iso)
    missed = long[long.iso3.isna() & ~long.country.isin(["United States", "", "nan"])].country.value_counts()
    print("exercise participants not matched to a country:", missed.head(15).to_dict())
    n = long.dropna(subset=["iso3"]).drop_duplicates(["MMEID", "iso3"]).groupby(["iso3", "year"]).size().rename("n_exercises").reset_index()
    d = d.merge(n.assign(year=n.year.astype(int)), on=["iso3", "year"], how="left")
    d["exercises"] = np.log1p(d.n_exercises.fillna(0)).where(d.year >= 1980)

    p = pd.read_csv(REPO / "economy/data/raw/alliances/alliance_v4.1_by_directed_yearly.csv", usecols=["ccode1", "ccode2", "year", "defense"])
    pacts = set(zip(*[p[p.ccode1.eq(2) & p.defense.eq(1)][k] for k in ("ccode2", "year")]))
    d["pact"] = [int((cc, y) in pacts) for cc, y in zip(d.ccode, d.year)]

    v = pd.read_csv(ROOT / "data/processed/provider_panel.csv")
    v = v[v.provider.eq("us")][["iso3", "year", "vote_distance", "log_gdp", "log_population"]]
    d = d.merge(v, on=["iso3", "year"], how="left").sort_values(["iso3", "year"]).reset_index(drop=True)
    return d[d.year.between(1980, 2009)]


def main() -> None:
    d = panel()
    scale = d.vote_distance.std()
    g = d.groupby("iso3")
    d["ahead"] = (g.vote_distance.shift(-5) - d.vote_distance).where(g.year.shift(-5).eq(d.year + 5)) / scale
    d["behind"] = (d.vote_distance - g.vote_distance.shift(5)).where(g.year.shift(5).eq(d.year - 5)) / scale
    d["level_behind"] = g.vote_distance.shift(5) / scale
    d["level"] = d.vote_distance / scale
    d[["iso3", "year", *TOOLS]].groupby("year")[TOOLS].agg(lambda s: (s > 0).mean()).round(3).to_csv(ART / "instruments_share_by_year.csv")
    d[TOOLS].corr().round(3).to_csv(ART / "instruments_correlations.csv")
    print(d[TOOLS].corr().round(2).to_string())

    rows = []
    for name, y, level in (("next five years", "ahead", "level"), ("five years before (check)", "behind", "level_behind")):
        k = d.dropna(subset=[y, level, *TOOLS]).copy()
        for x in TOOLS:
            k[x] = z(k[x])
        m = clustered(f"{y} ~ {' + '.join(TOOLS)} + {level} + C(iso3) + C(year)", k)
        joint = float(m.wald_test(", ".join(f"{x} = 0" for x in TOOLS), scalar=True).pvalue)
        for i, x in enumerate(TOOLS, 1):
            rows.append((f"I{i} {x}: closer UN votes" if y == "ahead" else f"{x}: UN votes", name, m.params[x], m.bse[x], m.pvalues[x], int(m.nobs), k.iso3.nunique(), joint))
        if y == "ahead":  # one instrument at a time, for comparison with the joint model
            for x in TOOLS:
                one = clustered(f"{y} ~ {x} + {level} + C(iso3) + C(year)", k)
                rows.append((f"{x} alone: UN votes", name, one.params[x], one.bse[x], one.pvalues[x], int(one.nobs), k.iso3.nunique(), np.nan))
    follow = pd.DataFrame(rows, columns=["test", "window", "b", "se", "p", "n", "countries", "p_all_five_zero"])

    rows = []
    controls = "log_gdp + log_population + vote_distance + C(year)"
    k = d.dropna(subset=[*TOOLS, "bmr", "log_gdp", "log_population", "vote_distance"]).copy()
    for x in TOOLS:
        k[f"z_{x}"] = z(k[x])
    k["visible_minus_quiet"] = (k.z_pact + k.z_exercises) / 2 - (k.z_arms + k.z_officers) / 2
    for label, y, x, formula in (("T1 officers where there is a defence pact", "z_officers", "pact", f"z_officers ~ pact + {controls}"),
                                 ("T2 arms where there is a defence pact", "z_arms", "pact", f"z_arms ~ pact + {controls}"),
                                 ("T3 visible minus quiet instruments, by democracy", "visible_minus_quiet", "bmr", f"visible_minus_quiet ~ bmr + {controls}"),
                                 ("officers where there is a defence pact, within country (check)", "z_officers", "pact", "z_officers ~ pact + log_gdp + log_population + vote_distance + C(iso3) + C(year)"),
                                 ("arms where there is a defence pact, within country (check)", "z_arms", "pact", "z_arms ~ pact + log_gdp + log_population + vote_distance + C(iso3) + C(year)"),
                                 ("each instrument by democracy: officers", "z_officers", "bmr", f"z_officers ~ bmr + {controls}"), ("each instrument by democracy: arms", "z_arms", "bmr", f"z_arms ~ bmr + {controls}"),
                                 ("each instrument by democracy: troops", "z_troops", "bmr", f"z_troops ~ bmr + {controls}"), ("each instrument by democracy: exercises", "z_exercises", "bmr", f"z_exercises ~ bmr + {controls}"),
                                 ("each instrument by democracy: pact", "z_pact", "bmr", f"z_pact ~ bmr + {controls}")):
        m = clustered(formula, k)
        rows.append((label, m.params[x], m.bse[x], m.pvalues[x], int(m.nobs), k.iso3.nunique()))
    k = d.dropna(subset=["officers", "russian_share"]).copy()
    k["z_officers"], k["z_share"] = z(k.officers), z(k.russian_share)
    m = clustered("z_officers ~ z_share + C(iso3) + C(year)", k)
    rows.append(("T4 officers when more of the state's arms come from the Soviet Union or Russia, within country", m.params["z_share"], m.bse["z_share"], m.pvalues["z_share"], int(m.nobs), k.iso3.nunique()))
    # Added after the results: is T4 only the end of the Cold War, when the Soviet bloc changed sides at once?
    for label, part in (("officers and the Soviet share, 1980-1991 (added after results)", k[k.year <= 1991]), ("officers and the Russian share, 1992-2009 (added after results)", k[k.year >= 1992])):
        m = clustered("z_officers ~ z_share + C(iso3) + C(year)", part)
        rows.append((label, m.params["z_share"], m.bse["z_share"], m.pvalues["z_share"], int(m.nobs), part.iso3.nunique()))
    both = k.assign(us_officers=k.numberstudents > 0, russian_arms=k.russian_share > .2)
    pd.crosstab(both.russian_arms, both.us_officers, normalize="index").round(3).to_csv(ART / "instruments_both_camps.csv")
    print(pd.crosstab(both.russian_arms, both.us_officers, normalize="index").round(3).to_string())
    sub = pd.DataFrame(rows, columns=["test", "b", "se", "p", "n", "countries"])

    designed = pd.concat([follow[follow.test.str.match(r"I\d ")].p, sub[sub.test.str.match(r"T\d ")].p])
    holm = multipletests(designed, method="holm")[1]
    follow.loc[follow.test.str.match(r"I\d "), "p_holm"] = holm[:5]
    sub.loc[sub.test.str.match(r"T\d "), "p_holm"] = holm[5:]
    follow.round(4).to_csv(ART / "instruments_follow_tests.csv", index=False)
    sub.round(4).to_csv(ART / "instruments_substitution_tests.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 100)
    print(follow.round(4).to_string(index=False))
    print(sub.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
