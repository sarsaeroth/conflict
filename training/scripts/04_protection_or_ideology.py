"""Training step 04: do states train with the United States out of ideological closeness or for protection from its rivals? (design in conflict-zdj.9.15)

Ideology is regime type; UN voting is kept apart, since votes may themselves be given for protection. Threat is distance to the nearest of Russia, China, Iran and North Korea,
and two shocks in which the threat changed and regimes did not: Crimea (2014) and the Scarborough standoff (2012).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
REPO, ART = ROOT.parent, ROOT / "artifacts"
RIVALS = ["RUS", "CHN", "IRN", "PRK"]
NEAR_RUSSIA = "UKR GEO MDA AZE ARM BLR KAZ KGZ TJK TKM UZB FIN MNG".split()
RUSSIAN_ALLIES = "ARM BLR KAZ KGZ TJK".split()
DISPUTE_CHINA = "VNM PHL MYS BRN IDN IND BTN".split()
REGIME = {"Closed Autocracy": 0, "Electoral Autocracy": 1, "Electoral Democracy": 2, "Liberal Democracy": 3}
N_PERM = 10_000


def z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std()


def table() -> pd.DataFrame:
    codes = __import__("02_panel").codes()
    t = pd.read_stata(ROOT / "data/raw/train_the_world/traintheworld.tab")
    t = t[t.year.ge(1999) & t.NATOAndOthers.eq(0) & t.regforce.eq(1) & t.iraqaf.eq(0) & t.threat.eq(0)].dropna(subset=["log_trainees"]).copy()
    t["iso3"], t["regime"] = t.ccode.astype(int).map(codes), t.v2x_regime.astype(str).map(REGIME)
    g = pyreadr.read_r(str(REPO / "trade/data/raw/cepii_gravity/unpacked/Gravity_V202211.rds"))[None]
    g = g[g.iso3_d.isin(RIVALS) & g.year.eq(2015)][["iso3_o", "iso3_d", "dist"]].dropna()
    near = g.sort_values("dist").groupby("iso3_o").first()
    t["rival_km"], t["nearest_rival"] = t.iso3.map(near.dist), t.iso3.map(near.iso3_d)
    p = pd.read_csv(REPO / "trade/data/processed/influence_panel.csv", usecols=["iso3", "year", "gdp_usd", "region"])
    t = t.merge(p, on=["iso3", "year"], how="left")
    t["log_gdp"] = np.log(t.gdp_usd)
    return t[~t.iso3.isin(RIVALS)]


def shock(t: pd.DataFrame, treated: list[str], year: int, label: str) -> list[tuple]:
    """Gap in log trainees between the hit countries and the rest in a window, country and year held fixed; p from random draws of as many countries."""
    k = t.dropna(subset=["log_trainees"]).reset_index(drop=True)
    countries = np.array(sorted(k.iso3.unique()))
    where = pd.Categorical(k.iso3, categories=countries).codes
    d = np.column_stack([pd.get_dummies(k.iso3).to_numpy(float), pd.get_dummies(k.year).to_numpy(float)[:, 1:]])
    take_out = d @ np.linalg.pinv(d.T @ d) @ d.T
    y = k.log_trainees.to_numpy() - take_out @ k.log_trainees.to_numpy()
    n = len(set(treated) & set(countries))
    rng, out = np.random.default_rng(2026), []

    def gaps(hit: np.ndarray, window: np.ndarray) -> np.ndarray:
        x = hit[where] * window[:, None]  # rows by draws
        x = x - take_out @ x
        return (x * y[:, None]).sum(0) / (x * x).sum(0)

    draws = np.zeros((len(countries), N_PERM))
    for j in range(N_PERM):
        draws[rng.choice(len(countries), n, replace=False), j] = 1
    real = np.isin(countries, treated).astype(float)[:, None]
    for name, window in (("after the shock", k.year.ge(year)), ("the three years before (check)", k.year.between(year - 3, year - 1))):
        w = window.to_numpy(float)
        seen = float(gaps(real, w)[0])
        null = np.concatenate([gaps(draws[:, i:i + 500], w) for i in range(0, N_PERM, 500)])
        out.append((label, name, seen, float(np.exp(seen)), (1 + (np.abs(null) >= abs(seen)).sum()) / (N_PERM + 1), float(np.exp(np.quantile(np.abs(null), .95))), n, len(countries)))
    return out


def main() -> None:
    t = table()
    m = t.dropna(subset=["regime", "ideal_point", "rival_km", "log_gdp", "log_wb_pop", "region"]).groupby("iso3").agg(
        trainees=("log_trainees", "mean"), regime=("regime", "mean"), votes=("ideal_point", "mean"), rival_km=("rival_km", "first"),
        log_gdp=("log_gdp", "mean"), log_pop=("log_wb_pop", "mean"), region=("region", "first"), years=("year", "size"))
    m = m[m.years >= 5]
    m["near"] = -z(np.log(m.rival_km))  # higher = nearer a rival
    for c in ("trainees", "regime", "votes"):
        m[c] = z(m[c])
    rows = []
    controls = " + log_gdp + log_pop + C(region)"
    full = smf.ols("trainees ~ near + regime + votes" + controls, m).fit(cov_type="HC3")
    rows.append(("P1 nearer a rival, more training", full.params["near"], full.bse["near"], full.pvalues["near"]))
    rows.append(("P2 more democratic, more training", full.params["regime"], full.bse["regime"], full.pvalues["regime"]))
    rows.append(("(votes with the US, same model)", full.params["votes"], full.bse["votes"], full.pvalues["votes"]))
    inter = smf.ols("trainees ~ near * regime + votes" + controls, m).fit(cov_type="HC3")
    rows.append(("P3 nearness matters differently by regime (interaction)", inter.params["near:regime"], inter.bse["near:regime"], inter.pvalues["near:regime"]))
    votes = smf.ols("votes ~ near + regime" + controls, m).fit(cov_type="HC3")
    rows.append(("P4 nearer a rival, votes closer to the US", votes.params["near"], votes.bse["near"], votes.pvalues["near"]))
    rows.append(("(more democratic, votes closer to the US)", votes.params["regime"], votes.bse["regime"], votes.pvalues["regime"]))
    s = pd.DataFrame(rows, columns=["claim", "b", "se", "p"])
    s["countries"] = len(m)
    s.round(4).to_csv(ART / "protection_tests.csv", index=False)

    sh = shock(t, NEAR_RUSSIA, 2014, "P5 near Russia, from 2014") + shock(t, DISPUTE_CHINA, 2012, "P6 dispute with China, from 2012")
    sh += shock(t, [c for c in NEAR_RUSSIA if c not in RUSSIAN_ALLIES], 2014, "near Russia and not its ally, from 2014") + shock(t, RUSSIAN_ALLIES, 2014, "Russia's allies, from 2014")
    demo = t.groupby("iso3").regime.mean()
    for label, group, year in (("near Russia", NEAR_RUSSIA, 2014), ("dispute with China", DISPUTE_CHINA, 2012)):
        sh += shock(t, [c for c in group if demo.get(c, np.nan) >= 1.5], year, f"P7 {label}, democracies") + shock(t, [c for c in group if demo.get(c, np.nan) < 1.5], year, f"P7 {label}, autocracies")
    h = pd.DataFrame(sh, columns=["group", "window", "log_gap", "ratio", "p", "ratio_needed_for_p05", "countries_hit", "countries"])
    h.round(4).to_csv(ART / "protection_shocks.csv", index=False)

    head = pd.concat([s[s.claim.str.startswith("P")][["claim", "p"]], h[h.group.str.match("P[56]") & h.window.eq("after the shock")].rename(columns={"group": "claim"})[["claim", "p"]]], ignore_index=True)
    head["p_holm"] = multipletests(head.p, method="holm")[1]
    head.round(4).to_csv(ART / "protection_headline.csv", index=False)
    by = t[t.iso3.isin(NEAR_RUSSIA + DISPUTE_CHINA)].assign(group=lambda d: np.where(d.iso3.isin(NEAR_RUSSIA), "near Russia", "dispute with China"))
    by["trainees"] = np.expm1(by.log_trainees)
    by.groupby(["group", "year"]).trainees.sum().round(0).unstack(0).to_csv(ART / "protection_trainees_by_year.csv")
    near = by[by.group.eq("near Russia")].assign(who=lambda d: np.where(d.iso3.isin(["UKR", "GEO"]), "Ukraine and Georgia", "the other eleven"))
    near.groupby(["who", "year"]).trainees.sum().round(0).unstack(0).to_csv(ART / "protection_near_russia_by_year.csv")
    pd.set_option("display.width", 250)
    for x in (s, h, head):
        print(x.round(3).to_string(index=False), "\n")
    print(m.loc[m.index.intersection(NEAR_RUSSIA + DISPUTE_CHINA), ["trainees", "regime", "votes", "near"]].round(2))


if __name__ == "__main__":
    main()
