"""Drafting step 06: do democracies recruit fewer foreigners to fight, or do they just live in safer places?

Nieman and Gibler (2023) argue that many 'democratic differences' belong to peaceful surroundings. Threat here is their idea built
more simply: the highest predicted chance of a fatal dispute with a land neighbour. Tests and the rule for the verdict were fixed
beforehand in conflict-ezz.2. Also: did democracy's effect change over time (Nieman 2016), and does it matter that the company
data cover only countries at war. Needs trade/data/raw/cepii_gravity (borders) and cyber/data/raw/mid (disputes; Correlates of War
forbids redistribution, so only estimates are written out, no country rows).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
import statsmodels.api as sm
from scipy.stats import norm

three, four = import_module("03_who_recruits_foreigners"), import_module("04_who_hires_companies")
base, RAW, ART = three.base, three.RAW, three.ART
REPO = Path(__file__).resolve().parents[2]
FIRST, LAST = 1948, 2014  # borders start in 1948, disputes end in 2014
Y = "new_fighters"
TIME = [f"{Y}_t{k}" for k in (1, 2, 3)]
CONTROLS = ["war", "ln_pop", "ln_gdp_pc", *TIME]
AROUND = ["threat", "war_next_door", "neighbours_democracy", "no_neighbours"]
BREAKS, N_SIM, N_POWER = range(1960, 2006), 2_000, 300
# CEPII country codes to the country table's numbers. Cuba is left out (its only 'border' is Guantanamo), as are territories.
COW = {"AFG": 700, "AGO": 540, "ALB": 339, "AND": 232, "ARE": 696, "ARG": 160, "ARM": 371, "AUT": 305, "AZE": 373, "BDI": 516, "BEL": 211, "BEN": 434, "BFA": 439,
       "BGD": 771, "BGR": 355, "BIH": 346, "BLR": 370, "BLZ": 80, "BOL": 145, "BRA": 140, "BRN": 835, "BTN": 760, "BWA": 571, "CAF": 482, "CAN": 20, "CHE": 225,
       "CHL": 155, "CHN": 710, "CIV": 437, "CMR": 471, "COD": 490, "COG": 484, "COL": 100, "CRI": 94, "CSK": 315, "CZE": 316, "DDR": 265, "DEU.1": 260, "DEU.2": 260,
       "DJI": 522, "DNK": 390, "DOM": 42, "DZA": 615, "ECU": 130, "EGY": 651, "ERI": 531, "ESP": 230, "EST": 366, "ETH.1": 530, "ETH.2": 530, "FIN": 375, "FRA": 220,
       "GAB": 481, "GBR": 200, "GEO": 372, "GHA": 452, "GIN": 438, "GMB": 420, "GNB": 404, "GNQ": 411, "GRC": 350, "GTM": 90, "GUY": 110, "HND": 91, "HRV": 344,
       "HTI": 41, "HUN": 310, "IDN.1": 850, "IDN.2": 850, "IND": 750, "IRL": 205, "IRN": 630, "IRQ": 645, "ISR": 666, "ITA": 325, "JOR": 663, "KAZ": 705, "KEN": 501,
       "KGZ": 703, "KHM": 811, "KOR": 732, "KWT": 690, "LAO": 812, "LBN": 660, "LBR": 450, "LBY": 620, "LIE": 223, "LSO": 570, "LTU": 368, "LUX": 212, "LVA": 367,
       "MAR": 600, "MCO": 221, "MDA": 359, "MEX": 70, "MKD": 343, "MLI": 432, "MMR": 775, "MNE": 341, "MNG": 712, "MOZ": 541, "MRT": 435, "MWI": 553, "MYS.1": 820,
       "MYS.2": 820, "NAM": 565, "NER": 436, "NGA": 475, "NIC": 93, "NLD": 210, "NOR": 385, "NPL": 790, "OMN": 698, "PAK.1": 770, "PAK.2": 770, "PAN": 95, "PER": 135,
       "PNG": 910, "POL": 290, "PRK": 731, "PRT": 235, "PRY": 150, "QAT": 694, "ROU": 360, "RUS": 365, "RWA": 517, "SAU": 670, "SCG": 345, "SDN.1": 625, "SDN.2": 625,
       "SEN": 433, "SLE": 451, "SLV": 92, "SMR": 331, "SOM": 520, "SRB": 345, "SSD": 626, "SUN": 365, "SUR": 115, "SVK": 317, "SVN": 349, "SWE": 380, "SWZ": 572,
       "SYR": 652, "TCD": 483, "TGO": 461, "THA": 800, "TJK": 702, "TKM": 701, "TLS": 860, "TUN": 616, "TUR": 640, "TZA": 510, "UGA": 500, "UKR": 369, "URY": 165,
       "USA": 2, "UZB": 704, "VEN": 101, "VNM.1": 816, "VNM.2": 816, "YEM.1": 678, "YEM.2": 678, "YMD": 680, "YUG": 345, "ZAF": 560, "ZMB": 551, "ZWE": 552}


def borders() -> pd.DataFrame:
    """Ordered pairs of states sharing a land border, by year; 1946 and 1947 take 1948's."""
    g = pyreadr.read_r(str(REPO / "trade" / "data" / "raw" / "cepii_gravity" / "unpacked" / "Gravity_V202211.rds"))[None]
    g = g[g.contig.eq(1) & g.year.between(FIRST, LAST) & g.country_exists_o.eq(1) & g.country_exists_d.eq(1)]
    g = pd.DataFrame({"year": g.year.astype(int), "a": g.country_id_o.astype(str).map(COW), "b": g.country_id_d.astype(str).map(COW)}).dropna()
    g = g[g.a.ne(g.b)].astype(int).drop_duplicates()
    return pd.concat([*(g[g.year.eq(FIRST)].assign(year=y) for y in (1946, 1947)), g], ignore_index=True).sort_values(["a", "b", "year"]).reset_index(drop=True)


def disputes() -> dict[tuple[int, int], list[tuple[int, int, bool, bool]]]:
    """Disputes by unordered pair: first year both were in it, last year, over territory, anyone killed."""
    m = pd.read_csv(REPO / "cyber" / "data" / "raw" / "mid" / "MIDB 5.0.csv")
    m["ccode"] = m.ccode.replace(three.TABLE_CODE)
    out: dict = {}
    for _, g in m.groupby("dispnum"):
        for a in g[g.sidea.eq(1)].itertuples():
            for b in g[g.sidea.eq(0)].itertuples():
                start, end = max(a.styear, b.styear), min(a.endyear, b.endyear)
                if start <= end:
                    land = 1 in (a.revtype1, a.revtype2, b.revtype1, b.revtype2)
                    out.setdefault((min(a.ccode, b.ccode), max(a.ccode, b.ccode)), []).append((start, end, land, max(a.fatality, b.fatality) > 0))
    return out


def threat(pairs: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Chance of a new fatal dispute in each pair-year, from that pair's record before the year. Nothing about regimes goes in."""
    known, u = disputes(), pairs[pairs.a.lt(pairs.b)].copy()
    rows = []
    for a, b, y in zip(u.a, u.b, u.year):
        past = [(min(e, y - 1), land) for s, e, land, _ in known.get((a, b), []) if s < y]
        last = max((e for e, _ in past), default=y - 60)
        rows.append((float(any(land and e >= y - 10 for e, land in past)), float(any(e >= y - 10 for e, _ in past)), min(y - last, 60) / 10,
                     float(any(s == y and dead for s, _, _, dead in known.get((a, b), [])))))
    u[["land10", "any10", "peace", "fatal"]] = rows
    u["peace2"], u["peace3"] = u.peace**2, u.peace**3
    x = sm.add_constant(u[["land10", "any10", "peace", "peace2", "peace3"]])
    m = sm.Logit(u.fatal, x).fit(disp=0, maxiter=200)
    u["chance"] = m.predict(x)
    rank = u.chance.rank()
    n1 = u.fatal.sum()
    auc = (rank[u.fatal.eq(1)].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(u) - n1))
    both = pd.concat([u[["a", "b", "year", "chance"]], u.rename(columns={"a": "b", "b": "a"})[["a", "b", "year", "chance"]]])
    return both, {"pair_years": len(u), "new_fatal_disputes": int(n1), "auc": float(auc), **m.params.drop("const").to_dict()}


def surroundings(d: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    pairs, about = threat(borders())
    w = three.wars().rename(columns={"ccode": "b"})[["b", "year", "war_home"]]
    w = pd.concat([w, w.assign(year=w.year + 1)]).groupby(["b", "year"]).war_home.max().reset_index()
    v = next(iter(pyreadr.read_r(str(RAW / "vdem" / "vdem.RData")).values()))[["COWcode", "year", "v2x_polyarchy"]].dropna().astype({"year": int})
    v["b"] = v.COWcode.astype(int).replace(three.TABLE_CODE)
    v = v.groupby(["b", "year"]).v2x_polyarchy.mean().rename("score").reset_index()
    n = pairs.merge(w, on=["b", "year"], how="left").merge(v, on=["b", "year"], how="left")
    n["war_home"] = n.war_home.fillna(0)
    n = n.groupby(["a", "year"]).agg(threat=("chance", "max"), war_next_door=("war_home", "mean"), neighbours_democracy=("score", "mean")).reset_index().rename(columns={"a": "ccode"})
    d = d[d.year.le(LAST)].merge(n, on=["ccode", "year"], how="left")
    d["no_neighbours"] = d.threat.isna().astype(float)
    d[["threat", "war_next_door"]] = d[["threat", "war_next_door"]].fillna(0)
    d["neighbours_democracy"] = d.neighbours_democracy.fillna(d.neighbours_democracy.mean())
    d["threat"] /= d.threat.std()
    return d, about


def newton(x: np.ndarray, y: np.ndarray, start: np.ndarray, steps: int = 25) -> tuple[np.ndarray, np.ndarray]:
    b = start.copy()
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(x @ b, -30, 30)))
        w = p * (1 - p)
        move = np.linalg.solve(x.T @ (x * w[:, None]) + 1e-6 * np.eye(x.shape[1]), x.T @ (y - p))
        b += np.clip(move, -3, 3)
        if np.abs(move).max() < 1e-5:
            break
    return b, 1 / (1 + np.exp(-np.clip(x @ b, -30, 30)))


def weighted_logit(x: np.ndarray, y: np.ndarray, weight: np.ndarray, group: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted logit with errors clustered by country (the weights are taken as known)."""
    b = np.zeros(x.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-(x @ b)))
        bread = np.linalg.inv(x.T @ (x * (weight * p * (1 - p))[:, None]))
        b += bread @ (x.T @ (weight * (y - p)))
    u = pd.DataFrame(x * (weight * (y - 1 / (1 + np.exp(-(x @ b)))))[:, None]).groupby(group).sum().to_numpy()
    n, k = len(u), len(y)
    return b, np.sqrt(np.diag(bread @ (u.T @ u) @ bread) * n / (n - 1) * (k - 1) / (k - x.shape[1]))


class Break:
    """Score test for democracy's effect changing at a year, the general level being free to change at the same year; largest over years."""

    def __init__(self, s: pd.DataFrame, others: list[str]):
        self.year, self.dem = s.year.to_numpy(), s.democracy.to_numpy(float)
        o = s[others].astype(float)
        self.x = np.column_stack([np.ones(len(s)), (o - o.mean()) / o.std().replace(0, 1), self.dem])
        self.start = np.zeros(self.x.shape[1])

    def scan(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b0, _ = newton(self.x, y, self.start)
        z, start = [], np.append(b0, 0.0)
        for t in BREAKS:
            post = (self.year >= t).astype(float)
            x = np.column_stack([self.x, post])
            b, p = newton(x, y, start)
            w, e = p * (1 - p), self.dem * post
            e = e - x @ np.linalg.solve(x.T @ (x * w[:, None]) + 1e-6 * np.eye(x.shape[1]), x.T @ (w * e))
            z.append(e @ (y - p) / np.sqrt(w @ (e * e)))
        return np.array(z), b0


def main() -> None:
    d, about = surroundings(three.prepare()[0])
    print({k: round(v, 3) for k, v in about.items()})
    need = [Y, "democracy", *CONTROLS, *AROUND]
    s = d.dropna(subset=need).reset_index(drop=True)
    print(f"rows {len(s)}, countries {s.ccode.nunique()}, new policies {int(s[Y].sum())}; threat, democracies (over 0.5) {s[s.v2x_polyarchy.gt(.5)].threat.mean():.2f} "
          f"against {s[s.v2x_polyarchy.le(.5)].threat.mean():.2f} in standard deviations; r(democracy, threat) {s.democracy.corr(s.threat):.2f}, r(democracy, neighbours') {s.democracy.corr(s.neighbours_democracy):.2f}")
    rows = []

    def run(label: str, kind: str, x: pd.DataFrame, term: str, others: list[str]) -> None:
        x = x.dropna(subset=[Y, term, *others]).reset_index(drop=True)
        m = base.logit(x, Y, [term, *others])
        rows.append((label, kind, term, m.params[term], m.bse[term], m.pvalues[term], three.flip(x, Y, term, others), int(m.nobs), x.ccode.nunique(), int(x[Y].sum())))

    run("democracy, as in step 03", "baseline", s, "democracy", CONTROLS)
    run("democracy, with neighbourhood held fixed", "A1", s, "democracy", [*CONTROLS, *AROUND])
    run("territorial threat raises recruiting", "A3", s, "threat", ["democracy", *CONTROLS, *[c for c in AROUND if c != "threat"]])
    for label, some in (("threat only", ["threat", "no_neighbours"]), ("war next door only", ["war_next_door", "no_neighbours"]), ("neighbours' democracy only", ["neighbours_democracy", "no_neighbours"])):
        run(f"democracy, {label}", "detail", s, "democracy", [*CONTROLS, *some])
    run("war next door raises recruiting", "detail", s, "war_next_door", ["democracy", *CONTROLS, "threat", "neighbours_democracy", "no_neighbours"])
    run("neighbours' democracy", "detail", s, "neighbours_democracy", ["democracy", *CONTROLS, "threat", "war_next_door", "no_neighbours"])
    for label, c in (("rivals counted by others, to 2010", "rivalry"), ("target of a territorial claim, to 2001", "claim_tgt"), ("target of a dispute that year", "mid_incid_tgt")):
        run(f"democracy, other measure of threat: {label}", "detail", s, "democracy", [*CONTROLS, c])
    run("threat, war not held fixed (added after results were seen)", "detail", s, "threat", ["democracy", *[c for c in CONTROLS if c != "war"], "no_neighbours"])
    run("democracy, war not held fixed (added after results were seen)", "detail", s, "democracy", [*[c for c in CONTROLS if c != "war"], *AROUND])
    # A2: like with like. Own intercept for every decade x war x third of threat; groups without a policy carry no information and drop out
    s["group"] = (s.year // 10).astype(int).astype(str) + s.war.astype(int).astype(str) + pd.qcut(s.threat.rank(method="first"), 3, labels=False).astype(str)
    g = s[s.groupby("group")[Y].transform("sum").gt(0)].reset_index(drop=True)
    dummies = pd.get_dummies(g.group, prefix="g", drop_first=True, dtype=float)
    run("democracy, same decade, same war status, similar threat", "A2", pd.concat([g, dummies], axis=1), "democracy", ["ln_pop", "ln_gdp_pc", *dummies.columns])
    r = pd.DataFrame(rows, columns=["claim", "kind", "term", "b", "se", "p_cluster", "p_flip", "n", "countries", "new_policies"])

    full, kept = r.b[0], r.b[1] / r.b[0]
    p = r.loc[1, ["p_cluster", "p_flip"]].max()
    verdict = "stands" if p < .05 and kept >= .5 else "explained by the neighbourhood" if p >= .05 and kept < .5 else "undecided"
    print(f"A1: {full:.2f} to {r.b[1]:.2f}, {kept:.0%} left, p {p:.4f}: {verdict}")
    every = []
    for c in s.loc[s[Y].eq(1), "ccode"].unique():
        x = s[s.ccode.ne(c)]
        every.append((c, base.logit(x, Y, ["democracy", *CONTROLS, *AROUND]).params["democracy"]))
    b = [v for _, v in every]
    print(f"A5: leaving out each recruiting country in turn, b from {min(b):.2f} to {max(b):.2f} (weakest without {min(every, key=lambda t: -t[1])[0]})")
    r["share_of_baseline"] = np.where(r.term.eq("democracy"), r.b / full, np.nan)
    r.round(4).to_csv(ART / "neighbourhood_tests.csv", index=False)
    print(r.round(3).to_string(index=False))

    # A4: a break in democracy's effect
    k = Break(s, CONTROLS)
    y = s[Y].to_numpy(float)
    z, b0 = k.scan(y)
    null = 1 / (1 + np.exp(-(k.x @ b0)))
    rng = np.random.default_rng(2026)
    top = np.array([np.abs(k.scan((rng.random(len(s)) < null).astype(float))[0]).max() for _ in range(N_SIM)])
    seen, year, cut = np.abs(z).max(), list(BREAKS)[int(np.abs(z).argmax())], np.quantile(top, .95)
    out = [("largest change in democracy's effect, 1960-2005", year, z[np.abs(z).argmax()], (1 + (top >= seen - 1e-12).sum()) / (N_SIM + 1), np.nan)]
    for label, before, after in (("power: democracy matters only after 1990", 0.0, b0[-1]), ("power: democracy matters only before 1990", b0[-1], 0.0)):
        base_eta = k.x[:, :-1] @ b0[:-1] + k.dem * np.where(k.year >= 1990, after, before)
        hits = [np.abs(k.scan((rng.random(len(s)) < 1 / (1 + np.exp(-base_eta))).astype(float))[0]).max() > cut for _ in range(N_POWER)]
        out.append((label, 1990, np.nan, np.nan, float(np.mean(hits))))
    for label, part in (("democracy, 1946-1989", s.year.lt(1990)), ("democracy, 1990-2014", s.year.ge(1990))):
        m = base.logit(s[part], Y, ["democracy", *CONTROLS])
        out.append((label, 1990, m.params["democracy"], m.pvalues["democracy"], np.nan))
    t = pd.DataFrame(out, columns=["what", "year", "z_or_b", "p", "power"])
    t.round(4).to_csv(ART / "neighbourhood_break.csv", index=False)
    print(t.round(3).to_string(index=False))

    # B1: companies are only counted in countries at war; weight those back to all countries
    q = three.prepare()[0]
    q = q[q.year.between(1980, 2015) & ~q.ccode.between(200, 399) & ~q.ccode.isin([710, 850])].copy()
    c = four.cmad()
    home = c[c.Clnt.eq(1) & c.Serv.isin([1, 4])].groupby(["ccode", "year"]).size().rename("hired").reset_index()
    q = q.merge(home, on=["ccode", "year"], how="left")
    q["hired"] = q.hired.notna().astype(float)
    for e in (1, 2, 3):
        q[f"y{e}"] = ((q.year - 1998) / 10) ** e
    q = q.dropna(subset=["democracy", "ln_pop", "ln_gdp_pc", "coup5"]).reset_index(drop=True)
    pick = sm.add_constant(q[["democracy", "ln_pop", "ln_gdp_pc", "coup5", "y1", "y2", "y3"]].astype(float))
    q["weight"] = q.war_home.mean() / sm.Logit(q.war_home, pick).fit(disp=0).predict(pick)
    h = q[q.war_home.eq(1)].copy()
    h["weight"] = h.weight.clip(*h.weight.quantile([.01, .99]))
    x, rows = sm.add_constant(h[["democracy", "ln_pop", "ln_gdp_pc", "war_big"]].astype(float)), []
    for label, w in (("as in step 04", np.ones(len(h))), ("weighted back to all countries", h.weight / h.weight.mean())):
        b, se = weighted_logit(x.to_numpy(), h.hired.to_numpy(), np.asarray(w, float), h.ccode.to_numpy())
        rows.append((label, b[1], se[1], 2 * norm.sf(abs(b[1] / se[1])), len(h), int(h.hired.sum()), float(w.sum() ** 2 / (w**2).sum())))
    t = pd.DataFrame(rows, columns=["companies at home, democracy", "b", "se", "p", "n", "events", "effective_n"])
    t.round(4).to_csv(ART / "company_selection.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
