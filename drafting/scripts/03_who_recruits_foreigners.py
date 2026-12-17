"""Drafting step 03: which states start recruiting foreigners to fight, and is it to spare their own citizens?

Outcome: a new policy in Grasmeder's list (1946-2015, where the covariates end), by kind (own coding, handcoded_policies).
Casualty politics predicts democracy x war > 0. Guarding the ruler predicts that personal dictatorships and coup-threatened states recruit.
War: the state is a party to an armed conflict in UCDP/PRIO, at home or abroad, the year before or the same year.
Every claim needs two tests: a logit with errors clustered by country, and a score test whose null flips the sign of whole countries at random.
The design (conflict-zdj.5.21) planned to swap countries' regime histories; that is run for democracy alone, because a swap cannot hold
the main effects fixed when an interaction is tested. Sign flips can.
"""
from __future__ import annotations

from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parents[1]
RAW, OUT, ART = HERE / "data" / "raw", HERE / "data" / "processed", HERE / "artifacts"
base = import_module("02_replicate")
N_PERM, LAST = 10_000, 2015
# The country table keeps 260 for Germany, 678 for Yemen and 345 for Serbia throughout; other sources change number in 1990 or 2006
TABLE_CODE = {255: 260, 679: 678, 340: 345}


def wars() -> pd.DataFrame:
    """Country-years as a party to an armed conflict. State numbers are turned into the country table's."""
    u = pd.read_excel(RAW / "buying_survival" / "ucdp-prio-acd-221.xlsx")
    rows = []
    for r in u.itertuples():
        sides = [(r.gwno_a, 1), (r.gwno_a_2nd, 0), (r.gwno_b, 1), (r.gwno_b_2nd, 0)]
        home = {c.strip() for c in str(r.gwno_loc).split(",")}
        for codes, primary in sides:
            for c in str(codes).split(","):
                c = c.strip().removesuffix(".0")
                if c.isdigit():
                    rows.append((int(c), r.year, primary, int(c in home), int(r.intensity_level == 2)))
    w = pd.DataFrame(rows, columns=["ccode", "year", "primary", "home", "big"])
    w["ccode"] = w.ccode.replace(TABLE_CODE)
    g = w.groupby(["ccode", "year"])
    return pd.DataFrame({"war": g.size().gt(0).astype(int), "war_home": g.home.max(), "war_abroad": 1 - g.home.min(), "war_big": g.big.max()}).reset_index()


def prepare(kinds: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Country-years with the covariates and new policies by kind. `kinds` (obs, kind) replaces the first coder's sorting (step 07)."""
    kinds = pd.read_csv(RAW / "handcoded_policies" / "kinds.csv") if kinds is None else kinds
    d = base.legions()
    d = d[d.year.le(LAST)].merge(wars(), on=["ccode", "year"], how="left").sort_values(["ccode", "year"])
    for c in ("war", "war_home", "war_abroad", "war_big"):
        d[c] = d[c].fillna(0)
        d[c] = np.maximum(d[c], d.groupby("ccode")[c].shift().fillna(0))
    p = pd.read_csv(RAW / "legionnaires" / "Grasmeder_Leaning_on_Legionnaires_Legionnaire_Policies_List.tab", sep="\t")
    p = p.merge(kinds, on="obs", validate="one_to_one").rename(columns={"start": "year"})
    p["ccode"] = p.ccode.replace(TABLE_CODE)
    starts = pd.crosstab([p.ccode, p.year], p.kind).clip(upper=1).add_prefix("new_").reset_index()
    d = d.merge(starts, on=["ccode", "year"], how="left")
    new = [c for c in d if c.startswith("new_")]
    d[new] = d[new].fillna(0)
    d["new_fighters"] = d[["new_war", "new_guard"]].max(axis=1)
    d["new_any"] = d[new].max(axis=1)
    for y in ("new_fighters", "new_any", "new_war", "new_open_door"):
        t = d.groupby("ccode")[y].transform(base.since)
        for k in (1, 2, 3):
            d[f"{y}_t{k}"] = (t / 10) ** k
    d["democracy"] = d.v2x_polyarchy - d.v2x_polyarchy.mean()
    d["personalism"] = d.latent_personalism - d.latent_personalism.mean()
    coup = d.coupattempt.gt(0).astype(float)
    d["coup5"] = coup.groupby(d.ccode).transform(lambda s: s.shift().rolling(5, min_periods=1).max()).fillna(0)
    d["excluded"] = d.egippop.gt(d.egippop.median()).astype(float).where(d.egippop.notna())
    d["constraint"] = np.maximum(d.coup5, d.excluded)
    d["constraint"] -= d.constraint.mean()
    d["demXwar"], d["conXwar"] = d.democracy * d.war, d.constraint * d.war
    d["demXabroad"] = d.democracy * d.war_abroad
    return d, p


def score_parts(s: pd.DataFrame, y: str, term: str, others: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Residual of the model without the term, its weights, the control matrix, and the term with the controls taken out."""
    z = sm.add_constant(s[others].astype(float)).to_numpy()
    f = np.asarray(sm.Logit(s[y].to_numpy(float), z).fit(disp=0, maxiter=500, tol=1e-10).predict())
    w, x = f * (1 - f), s[term].to_numpy(float)
    return s[y].to_numpy(float) - f, w, z, x - z @ np.linalg.lstsq(z * np.sqrt(w)[:, None], x * np.sqrt(w), rcond=None)[0]


def flip(s: pd.DataFrame, y: str, term: str, others: list[str]) -> float:
    r, _, _, x = score_parts(s, y, term, others)
    c = pd.Series(r * x).groupby(s.ccode.to_numpy()).sum().to_numpy()
    sign = np.random.default_rng(2026).choice([-1.0, 1.0], size=(N_PERM, len(c)))
    return float((1 + (np.abs(sign @ c) >= abs(c.sum()) - 1e-12).sum()) / (N_PERM + 1))


def swap(s: pd.DataFrame, y: str, term: str, others: list[str]) -> float:
    """Give every country another's whole history of the term; years the donor lacks take its nearest year."""
    r, w, z, _ = score_parts(s, y, term, others)
    wide = s.pivot(index="year", columns="ccode", values=term).sort_index().ffill().bfill()
    row, col, v = wide.index.get_indexer(s.year), wide.columns.get_indexer(s.ccode), wide.to_numpy()
    half = np.linalg.pinv(z.T @ (z * w[:, None]))

    def stat(x: np.ndarray) -> float:
        x = x - z @ (half @ (z.T @ (w * x)))
        return abs(r @ x) / np.sqrt(w @ (x * x))
    seen, rng = stat(s[term].to_numpy(float)), np.random.default_rng(2026)
    return (1 + sum(stat(v[row, rng.permutation(v.shape[1])[col]]) >= seen - 1e-12 for _ in range(N_PERM))) / (N_PERM + 1)


def firth(s: pd.DataFrame, y: str, x: list[str]) -> pd.Series:
    """Logit with Firth's penalty, which takes out the small-sample bias that rare events bring (King and Zeng 2001 warn of it)."""
    v = s[x].astype(float)
    z = np.column_stack([np.ones(len(s)), (v - v.mean()) / v.std()])
    t, b = s[y].to_numpy(float), np.zeros(z.shape[1])
    b[0] = np.log(t.mean() / (1 - t.mean()))
    for _ in range(500):
        f = 1 / (1 + np.exp(-z @ b))
        w = f * (1 - f)
        inv = np.linalg.inv(z.T @ (z * w[:, None]))
        lev = w * np.einsum("ij,jk,ik->i", z, inv, z)
        step = inv @ (z.T @ (t - f + lev * (.5 - f)))
        b += step * min(1, 2 / np.abs(step).max())
        if np.abs(step).max() < 1e-9:
            return pd.Series(b[1:] / v.std().to_numpy(), index=x)
    raise RuntimeError("Firth logit did not settle")


def main() -> None:
    d, p = prepare()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    def run(label: str, y: str, term: str, others: list[str], keep: pd.Series | None = None, histories: bool = False) -> None:
        o = others + [f"{y}_t{k}" for k in (1, 2, 3)]
        s = (d if keep is None else d[keep]).dropna(subset=[y, term, *o]).reset_index(drop=True)
        m = base.logit(s, y, [term, *o])
        scale = s[term].std() if not set(s[term].unique()) <= {0, 1} else 1
        rows.append((label, y.removeprefix("new_"), term, m.params[term], m.bse[term], m.pvalues[term], flip(s, y, term, o),
                     swap(s, y, term, o) if histories else np.nan, float(np.exp(m.params[term] * scale)), 2.8 * m.bse[term], int(m.nobs), s.ccode.nunique(), int(s[y].sum())))
        print(*rows[-1][:3], *(f"{v:.3f}" for v in rows[-1][3:10]), *rows[-1][10:], flush=True)

    size = ["ln_pop", "ln_gdp_pc"]
    for y in ("new_fighters", "new_any"):
        run("democracy", y, "democracy", ["war", *size], histories=True)
        run("being at war", y, "war", ["democracy", *size])
        run("casualty politics: democracy matters more at war", y, "demXwar", ["democracy", "war", *size])
        run("threat and constraint together", y, "conXwar", ["constraint", "war", "democracy", *size])
        run("coup attempt in the last five years", y, "coup5", ["war", "democracy", *size])
        run("personal rule, among dictatorships", y, "personalism", ["war", *size], d.personalism.notna(), histories=True)
        run("small population", y, "ln_pop", ["war", "democracy", "ln_gdp_pc"])
        run("high income", y, "ln_gdp_pc", ["war", "democracy", "ln_pop"])
    run("casualty politics abroad: democracy matters more in wars fought elsewhere", "new_fighters", "demXabroad", ["democracy", "war_abroad", "war_home", *size])
    run("democracy, among states fighting at home (added after results were seen)", "new_fighters", "democracy", ["war_big", *size], d.war_home.eq(1), histories=True)
    run("democracy, open-door laws", "new_open_door", "democracy", ["war", *size], histories=True)
    r = pd.DataFrame(rows, columns=["claim", "outcome", "term", "b", "se", "p_cluster", "p_flip", "p_swap", "odds_ratio_per_sd_or_yes", "smallest_detectable_b", "n", "countries", "starts"])
    r.round(4).to_csv(ART / "recruit_tests.csv", index=False)

    x = ["democracy", "war", *size, *(f"new_fighters_t{k}" for k in (1, 2, 3))]
    s = d.dropna(subset=["new_fighters", *x]).reset_index(drop=True)
    rare = pd.DataFrame({"ordinary logit": base.logit(s, "new_fighters", x).params[x], "rare-events correction": firth(s, "new_fighters", x)}).loc[["democracy", "war"]]
    rare.round(4).rename_axis("term").to_csv(ART / "rare_events_check.csv")
    print(rare)

    d["regime"] = pd.cut(d.v2x_polyarchy, [0, .25, .5, 1], labels=["closed (under 0.25)", "middle (0.25-0.5)", "democratic (over 0.5)"])
    t = d.dropna(subset=["regime"]).groupby(["regime", "war"], observed=True).agg(country_years=("year", "size"), fighters=("new_fighters", "sum"), open_door=("new_open_door", "sum"), any=("new_any", "sum")).reset_index()
    t["fighters_per_1000"] = (1000 * t.fighters / t.country_years).round(2)
    t.to_csv(ART / "recruit_rates.csv", index=False)
    print(t.to_string(index=False))
    print(p.kind.value_counts().to_string())


if __name__ == "__main__":
    main()
