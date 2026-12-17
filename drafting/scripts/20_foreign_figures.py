"""Drafting step 20: what the public counts of foreign recruits hold, and how far the same period grows when it is counted again. Describes; tests nothing."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, ART = ROOT / "data" / "raw" / "handcoded_foreigners", ROOT / "artifacts"


def main() -> None:
    f = pd.read_csv(RAW / "figures.csv", dtype={"from": str, "to": str, "as_of": str}).rename(columns={"from": "start", "to": "end"})
    bands, stop = pd.read_csv(RAW / "country_bands.csv"), pd.read_csv(RAW / "stop_list.csv")
    ours = f[f.who.eq("Ukraine project")]

    signed = ours[ours.measure.eq("signed") & ours.iso3.notna() & ours.start.isna()].sort_values("as_of").groupby("iso3").tail(1).set_index("iso3")
    dead = ours[ours.measure.eq("killed") & ours.iso3.notna()].sort_values("as_of").groupby("iso3").tail(1).set_index("iso3")
    c = bands.rename(columns={"recruits": "band_october_2026"})
    c["latest_count"], c["counted"] = c.iso3.map(signed.number).astype("Int64"), c.iso3.map(signed.as_of)
    c["killed"] = c.iso3.map(dead.number).astype("Int64")
    c["stop_list"] = c.iso3.map(stop.set_index("iso3").list.str.contains("confirmed by").map({True: "listed", False: "unconfirmed"})).fillna("no")
    c.to_csv(ART / "foreign_countries.csv", index=False)
    print(c[c.latest_count.notna()].sort_values("latest_count", ascending=False).to_string(index=False))
    t = pd.crosstab(c.stop_list, c.band_october_2026)[["1-99", "100-499", "500-999", "1000+"]]
    t.to_csv(ART / "foreign_bands_by_stop_list.csv")
    print(t)

    y = ours[ours.measure.eq("signed") & ours.end.notna() & ours.start.str[5:].eq("01")].copy()
    y["year"] = y.start.str[:4]
    y = y[y.start.str[:4].eq(y.end.str[:4])]
    y[["country", "year", "end", "number", "as_of"]].sort_values(["country", "year", "end", "as_of"]).to_csv(ART / "foreign_by_year.csv", index=False)
    full = y[y.end.str[5:].eq("12")]
    g = full.groupby(["country", "year"]).agg(first=("number", "first"), last=("number", "last"), counts=("number", "size"), first_as_of=("as_of", "min"), last_as_of=("as_of", "max"))
    full = full.sort_values("as_of")
    g["first"], g["last"] = full.groupby(["country", "year"]).number.first(), full.groupby(["country", "year"]).number.last()
    g = g[g.counts > 1].assign(growth=lambda d: d["last"] / d["first"])
    g.round(3).to_csv(ART / "foreign_recounted.csv")
    print(g.round(2))

    m = pd.read_csv(RAW / "contracts_by_month.csv")
    m["period"] = m.month.str[:4].where(m.month.ne("no date"), "no date")
    p = m.pivot_table(index="country", columns="period", values="contracts", aggfunc="sum", fill_value=0)
    p["listed"] = p.index.isin(["Vietnam"])
    p.to_csv(ART / "foreign_lists_by_year.csv")
    print(p)


if __name__ == "__main__":
    main()
