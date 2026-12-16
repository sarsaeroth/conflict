"""Drafting step 05: which African governments took in Wagner or the Africa Corps, and what happened to civilians afterwards.

Deployments: own list (data/raw/handcoded_wagner). Regimes and coups: V-Dem v16. Deaths: UCDP event data, read from the markets project.
Arrivals follow trouble, so a plain before-and-after misleads. Each arrival is set against other African country-months with a similar number of
deaths in the two years before (a third to three times as many), where no Russian force was present.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr

HERE = Path(__file__).resolve().parents[1]
RAW, ART = HERE / "data" / "raw", HERE / "artifacts"
UCDP = HERE.parent / "markets" / "data" / "raw" / "ucdp"
N_PERM, SPAN = 10_000, 24  # months on either side


def events() -> pd.DataFrame:
    cols = ["id", "type_of_violence", "side_a", "side_b", "country", "region", "date_start", "best", "deaths_civilians"]
    with zipfile.ZipFile(UCDP / "ged261-csv.zip") as z, z.open("GEDEvent_v26_1.csv") as f:
        e = [pd.read_csv(io.TextIOWrapper(f, "utf-8"), usecols=cols, low_memory=False)]
    for n in ("GEDEvent_v26_01_26_09.csv", "GEDEvent_v26_0_10.csv"):
        e.append(pd.read_csv(UCDP / n, usecols=cols, low_memory=False))
    e = pd.concat(e).drop_duplicates("id")
    e = e[e.region.eq("Africa")].copy()
    e["month"] = pd.to_datetime(e.date_start, format="mixed").dt.to_period("M")
    return e


def main() -> None:
    w = pd.read_csv(RAW / "handcoded_wagner" / "deployments.csv")
    w["month"] = pd.PeriodIndex(w.arrived, freq="M")
    e = events()
    last = e.month.max()
    print(f"{len(e):,} events in Africa to {last}")

    # 1. who took them in: each host in its year of arrival against the other African states at war that year, not yet hosts
    v = next(iter(pyreadr.read_r(str(RAW / "vdem" / "vdem.RData")).values()))
    v = v[["country_name", "country_text_id", "year", "v2x_polyarchy", "e_pt_coup_attempts"]].copy()
    v["year"] = v.year.astype(int)
    v = v[v.year.ge(2008)]
    african = set(e.country)
    deaths = e.groupby(["country", e.month.dt.year]).best.sum()
    fix = {"DR Congo (Zaire)": "COD", "Madagascar (Malagasy)": "MDG", "Zimbabwe (Rhodesia)": "ZWE", "Kingdom of eSwatini (Swaziland)": "SWZ", "Congo": "COG", "Ivory Coast": "CIV", "Gambia": "GMB"}
    code = v.drop_duplicates("country_name").set_index("country_name").country_text_id
    iso = {c: fix.get(c, code.get(c)) for c in african}
    assert all(isinstance(i, str) for i in iso.values()), iso
    back = {i: c for c, i in iso.items()}
    hosts = {r.iso3: int(r.arrived[:4]) for r in w.itertuples() if r.client == "government" and r.in_war and r.iso3 in back}
    taken = {r.iso3: int(r.arrived[:4]) for r in w.itertuples()}
    x = v.set_index(["country_text_id", "year"])
    coups = x.e_pt_coup_attempts
    print("coup record runs to", int(coups.dropna().index.get_level_values(1).max()))
    rows = []
    for year in sorted(set(hosts.values())):
        for c, i in iso.items():
            before = sum(deaths.get((c, y), 0) for y in (year - 2, year - 1))
            if (hosts.get(i) == year) or (before >= 25 and taken.get(i, 9999) > year):
                rows.append((year, c, i, int(hosts.get(i) == year), x.v2x_polyarchy.get((i, year - 1), np.nan),
                             int(sum(np.nan_to_num(coups.get((i, y), 0)) for y in range(year - 3, year)) > 0), before))
    s = pd.DataFrame(rows, columns=["year", "country", "iso3", "host", "democracy_year_before", "coup_attempt_3y_before", "deaths_2y_before"]).sort_values(["year", "host", "country"], ascending=[True, False, True])
    s.to_csv(ART / "wagner_hosts.csv", index=False)
    print(s.groupby(["year", "host"]).agg(n=("country", "size"), coup=("coup_attempt_3y_before", "sum"), democracy=("democracy_year_before", "mean"), deaths=("deaths_2y_before", "median")).round(2).to_string())
    rng, tests = np.random.default_rng(2026), []
    for col in ("democracy_year_before", "coup_attempt_3y_before", "deaths_2y_before"):
        t = s.dropna(subset=[col]).copy()
        t["x"] = t[col].astype(float) if col.startswith("coup") else t.groupby("year")[col].rank(pct=True)
        seen, draws = t.x[t.host.eq(1)].mean(), np.zeros(N_PERM)
        for _, g in t.groupby("year"):
            k, z = int(g.host.sum()), g.x.to_numpy()
            draws += np.array([rng.choice(z, k, replace=False).sum() for _ in range(N_PERM)])
        draws /= t.host.sum()
        p = (1 + (np.abs(draws - draws.mean()) >= abs(seen - draws.mean()) - 1e-12).sum()) / (N_PERM + 1)
        tests.append((f"hosts against states at war the same year: {col}", t[col][t.host.eq(1)].mean(), t[col][t.host.eq(0)].mean(), int(t.host.sum()), int(t.host.eq(0).sum()), p))

    # 2. what followed
    months = pd.period_range("2010-01", last, freq="M")
    gov = e.side_a.str.startswith("Government of") | e.side_a.str.contains("Wagner|Africa Corps", case=False)
    series = {
        "civilians killed by the government and its allies": e[e.type_of_violence.eq(3) & gov],
        "civilians killed by anyone, in one-sided attacks": e[e.type_of_violence.eq(3)],
        "all deaths in organised violence": e,
    }
    table = {k: x.pivot_table(index="month", columns="country", values="best", aggfunc="sum").reindex(index=months, columns=sorted(african)).fillna(0) for k, x in series.items()}
    total = table["all deaths in organised violence"]
    at = {m: n for n, m in enumerate(months)}
    h = w[w.iso3.isin(back) & w.in_war.eq(1) & w.client.eq("government")]
    present = {back[r.iso3]: at.get(r.month, len(months)) for r in w[w.iso3.isin(back)].itertuples()}
    detail = []
    for k, t in table.items():
        change = lambda c, n: float(np.log1p(t[c].iloc[n + 1:n + 1 + SPAN].mean()) - np.log1p(t[c].iloc[n - SPAN:n].mean()))
        seen, pools = [], []
        for r in h.itertuples():
            c, n = back[r.iso3], at[r.month]
            if n + 12 >= len(months):
                continue
            before = total[c].iloc[n - SPAN:n].sum()
            pool = [change(o, m) for o in total for m in range(SPAN, len(months) - SPAN) if o != c and m + SPAN < present.get(o, 10**6)
                    and before / 3 <= total[o].iloc[m - SPAN:m].sum() <= before * 3 and before > 0]
            owners = len({o for o in total for m in range(SPAN, len(months) - SPAN, 6) if o != c and m + SPAN < present.get(o, 10**6) and before / 3 <= total[o].iloc[m - SPAN:m].sum() <= before * 3})
            x = change(c, n)
            seen.append(x)
            pools.append(np.array(pool))
            detail.append((k, c, r.arrived, t[c].iloc[n - SPAN:n].mean(), t[c].iloc[n + 1:n + 1 + SPAN].mean(), min(SPAN, len(months) - n - 1), x, float(np.median(pool)), float((np.array(pool) >= x).mean()), owners))
        null = np.mean([p[rng.integers(0, len(p), N_PERM)] for p in pools], axis=0)
        centre = null.mean()
        tests.append((f"after arrival: {k}", float(np.mean(seen)), float(centre), len(seen), sum(map(len, pools)), (1 + (np.abs(null - centre) >= abs(np.mean(seen) - centre)).sum()) / (N_PERM + 1)))
    q = pd.DataFrame(detail, columns=["measure", "country", "arrived", "a_month_before", "a_month_after", "months_after", "log_change", "median_change_of_comparisons", "share_of_comparisons_as_high", "comparison_countries"])
    q.round(3).to_csv(ART / "wagner_after.csv", index=False)
    t = pd.DataFrame(tests, columns=["test", "hosts", "others", "n_hosts", "n_others", "p"])
    t.round(4).to_csv(ART / "wagner_tests.csv", index=False)
    print(q.round(2).to_string(index=False))
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
