"""Drafting step 24: recruiting at home and abroad side by side, by year. Five years and no comparison group: this describes and tests nothing."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, ART = ROOT / "data" / "raw", ROOT / "artifacts"
# share of foreigners among newly captured prisoners, per cent; the last is to September 2026 (stoprussianrecruiters.org, 23 September 2026)
PRISONERS = {"2022": .1, "2023": .5, "2024": 1.3, "2025": 4.8, "2026": 10.0}


def main() -> None:
    f = pd.read_csv(RAW / "handcoded_foreigners/figures.csv", dtype=str)
    f = f[f.country.eq("all foreigners") & f.measure.eq("signed") & f["from"].notna() & f.as_of.eq("2026-10-01")]
    foreign = pd.Series(f.number.astype(int).to_numpy(), index=f["from"].str[:4])
    n = pd.read_csv(RAW / "handcoded_signings/national.csv", dtype={"year": str, "to": str})
    # Two totals cover another stretch than the foreign counts and are scaled by days: the 2025 budget estimate (nine months) to the year, the 2026 official figure (to 8 December) to nine months
    n["contracts"] = n.contracts.astype(float)
    n.loc[n.year.eq("2025") & n["to"].eq("2025-09"), "contracts"] *= 365 / 273
    n.loc[n.year.eq("2026") & n.kind.eq("official"), "contracts"] *= 273 / 342
    b = pd.read_csv(ART / "russia_bonus_by_month.csv")
    b["year"] = b.month.str[:4]
    d = pd.read_csv(RAW / "russia_losses/region_kind_day.csv")
    d["year"] = (pd.Timestamp("2022-02-24") + pd.to_timedelta(d.day, unit="D")).dt.year.astype(str)
    k = d[d.kind.isin(["volunteers", "mobilised", "prisoners"])].pivot_table(index="year", columns="kind", values="deaths", aggfunc="sum", fill_value=0)
    t = pd.DataFrame({"period": ["Feb-Dec", "whole year", "whole year", "whole year", "Jan-Sep"]}, index=list("2022 2023 2024 2025 2026".split()))
    t["foreigners_identified"] = foreign
    t["contracts_low"], t["contracts_high"] = n.groupby("year").contracts.min().round(-3), n.groupby("year").contracts.max().round(-3)
    t["foreign_per_100_low"], t["foreign_per_100_high"] = 100 * t.foreigners_identified / t.contracts_high, 100 * t.foreigners_identified / t.contracts_low
    t["foreign_per_100_prisoners"] = pd.Series(PRISONERS)
    t["mean_regional_payment"] = b[b.month.le("2026-09")].groupby("year")["mean"].mean().round(-3)
    t = t.join(k.add_prefix("deaths_"))
    t.rename_axis("year").round(2).to_csv(ART / "russia_home_and_abroad.csv")
    print(t.round(2).T.to_string())

    q = d[d.kind.isin(["volunteers", "mobilised", "prisoners"])].copy()
    q["quarter"] = (pd.Timestamp("2022-02-24") + pd.to_timedelta(q.day, unit="D")).dt.to_period("Q").astype(str)
    q.pivot_table(index="quarter", columns="kind", values="deaths", aggfunc="sum", fill_value=0).to_csv(ART / "russia_deaths_by_kind.csv")

    c = pd.read_csv(ART / "foreign_countries.csv")
    exsov = "ARM AZE BLR EST GEO KAZ KGZ LTU LVA MDA TJK TKM UZB".split()
    s = c[c.iso3.isin(exsov)]
    known = int(s.latest_count.sum())
    pd.DataFrame([{"group": "former Soviet states, latest counts added up (Azerbaijan and the Baltic states have none)", "men": known, "share_of_45959": round(known / 45959, 3)},
                  {"group": "former Soviet states, among 6,947 foreign dead in leaked death records (NEST Centre, published total)", "men": None, "share_of_45959": .835}]).to_csv(ART / "foreign_soviet_share.csv", index=False)
    print(known, known / 45959)


if __name__ == "__main__":
    main()
