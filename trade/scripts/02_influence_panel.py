"""Trade step 02: a country-year panel of great-power presence and of alignment.

Presence is what a power puts into a country; alignment is what the country then does.
For every country and year this step records, for China, the United States and Russia:

- trade share: the power's share of the country's goods trade, exports plus imports
  (Harvard Growth Lab Atlas pair totals, SITC series, 1962-2024, CC0);
- for China only, official loans and grants committed that year as a share of the
  country's GDP (AidData, China's Global Loans and Grants 1.0, 2000-2023, ODC-By; records
  recommended for aggregation, adjusted nominal amounts; World Bank GDP, CC BY 4.0);
- the Pardee Center's index of the power's formal influence capacity over the country
  (FBIC, 1995-2025, CC0), an existing composite kept for comparison;
- voting distance: the gap between the country's and the power's ideal points in the UN
  General Assembly (Bailey, Strezhnev and Voeten, 1946-2025, CC0).

`lean_china` is distance to the United States minus distance to China: it rises when a
country's votes move toward China's and away from America's.

Writes data/processed/influence_panel.csv and artifacts/influence_panel_summary.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, ART = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "artifacts"
POWERS = {"CHN": "china", "USA": "us", "RUS": "russia"}


def trade_shares() -> pd.DataFrame:
    t = pd.read_csv(RAW / "atlas_trade" / "sitc_country_country_year.csv")
    t["total"] = t["export_value"] + t["import_value"]
    tot = t.groupby(["country_iso3_code", "year"])["total"].sum().rename("trade_total")
    out = tot.to_frame()
    for iso, name in POWERS.items():
        s = t[t["partner_iso3_code"] == iso].set_index(["country_iso3_code", "year"])
        out[f"trade_share_{name}"] = (s["total"] / tot).reindex(out.index).fillna(0.0)
        out[f"import_share_{name}"] = (s["import_value"] / t.groupby(["country_iso3_code", "year"])["import_value"].sum()).reindex(out.index).fillna(0.0)
    return out.rename_axis(["iso3", "year"]).reset_index()


def chinese_finance() -> pd.DataFrame:
    cols = ["Recommended_for_Aggregates", "Country_of_Activity_ISO3", "Commitment_Year", "Flow_Class", "Flow_Type_Simplified", "Infrastructure",
            "Adjusted_Amount_Nominal_USD", "Adjusted_Amount_Constant_USD_2023", "Rescue"]
    a = pd.read_excel(RAW / "aiddata_clg_global_v1" / "AidDatas_CLG_Global_Dataset_v1.0.xlsx", sheet_name="CLG-Global 1.0_Records", usecols=cols)
    a = a[(a["Recommended_for_Aggregates"] == "Yes") & a["Country_of_Activity_ISO3"].notna() & a["Commitment_Year"].notna()]
    a["year"] = a["Commitment_Year"].astype(int)
    a["amt"] = pd.to_numeric(a["Adjusted_Amount_Nominal_USD"], errors="coerce").fillna(0.0)
    a["amt_infra"] = a["amt"].where(a["Infrastructure"] == "Yes", 0.0)
    g = a.groupby(["Country_of_Activity_ISO3", "year"]).agg(china_finance_usd=("amt", "sum"), china_infrastructure_usd=("amt_infra", "sum"),
                                                              china_finance_records=("amt", "size")).reset_index()
    return g.rename(columns={"Country_of_Activity_ISO3": "iso3"})


def gdp() -> pd.DataFrame:
    f = next((RAW / "wdi" / "NY.GDP.MKTP.CD").glob("API_*.csv"))
    w = pd.read_csv(f, skiprows=4)
    w = w.melt(id_vars=["Country Code"], value_vars=[c for c in w.columns if c.isdigit()], var_name="year", value_name="gdp_usd")
    w["year"] = w["year"].astype(int)
    return w.rename(columns={"Country Code": "iso3"}).dropna(subset=["gdp_usd"])


def votes() -> pd.DataFrame:
    v = pd.read_csv(RAW / "unga_voting" / "IdealpointestimatesFP_2026FP.csv")[["iso3c", "year", "IdealPointFP"]].rename(columns={"iso3c": "iso3", "IdealPointFP": "ideal_point"})
    v = v.dropna().drop_duplicates(["iso3", "year"])
    for iso, name in POWERS.items():
        p = v[v["iso3"] == iso].set_index("year")["ideal_point"]
        v[f"vote_distance_{name}"] = (v["ideal_point"] - v["year"].map(p)).abs()
    v["lean_china"] = v["vote_distance_us"] - v["vote_distance_china"]
    return v


def fbic() -> pd.DataFrame:
    f = pd.read_csv(RAW / "fbic" / "Diplometrics_FBIC-excerpt_1995-2025_20261030.csv", usecols=["iso3a", "iso3b", "year", "unregionb", "fbic"])
    f = f[f["iso3a"].isin(POWERS)]
    w = f.pivot_table(index=["iso3b", "year"], columns="iso3a", values="fbic").rename(columns={k: f"fbic_{v}" for k, v in POWERS.items()}).reset_index()
    reg = f.drop_duplicates("iso3b").set_index("iso3b")["unregionb"]
    w["region"] = w["iso3b"].map(reg)
    return w.rename(columns={"iso3b": "iso3"})


def main() -> None:
    d = trade_shares().merge(votes(), on=["iso3", "year"], how="outer").merge(gdp(), on=["iso3", "year"], how="left")
    d = d.merge(chinese_finance(), on=["iso3", "year"], how="left").merge(fbic(), on=["iso3", "year"], how="left")
    d["region"] = d.groupby("iso3")["region"].transform(lambda s: s.ffill().bfill())
    in_window = d["year"].between(2000, 2023)
    for c in ("china_finance_usd", "china_infrastructure_usd", "china_finance_records"):
        d.loc[in_window, c] = d.loc[in_window, c].fillna(0.0)          # no record in the covered years = nothing committed
    d["china_finance_gdp"] = d["china_finance_usd"] / d["gdp_usd"]
    d["china_infrastructure_gdp"] = d["china_infrastructure_usd"] / d["gdp_usd"]
    d = d[~d["iso3"].isin(POWERS)].sort_values(["iso3", "year"]).reset_index(drop=True)
    d.to_csv(PROC / "influence_panel.csv", index=False)

    rows = []
    for c in [c for c in d.columns if c not in ("iso3", "year", "region")]:
        s = d.dropna(subset=[c])
        rows.append({"variable": c, "first_year": int(s["year"].min()), "last_year": int(s["year"].max()), "countries": s["iso3"].nunique(), "country_years": len(s),
                     "mean": s[c].mean(), "median": s[c].median()})
    t = pd.DataFrame(rows)
    t.to_csv(ART / "influence_panel_summary.csv", index=False)
    print(t.round(4).to_string(index=False))
    a = d[(d["region"] == "Africa")]
    print("\nAfrica, means by period:")
    a = a.assign(period=pd.cut(a["year"], [1999, 2007, 2015, 2023], labels=["2000-07", "2008-15", "2016-23"]))
    print(a.groupby("period", observed=True)[["trade_share_china", "trade_share_us", "trade_share_russia", "china_finance_gdp", "lean_china", "fbic_china", "fbic_us"]].mean().round(4).to_string())
    print("""
Caveats
- Coverage: Chinese finance 2000-2023 only; trade is goods only and the Atlas reconciles
  the two partners' reports, which can differ from either country's own figures; the
  influence index starts in 1995; voting covers UN members in years they voted.
- Coding: finance is commitments, not disbursements, dated to the year of commitment, and
  a year with no record is read as zero; amounts include loans at commercial rates.
- Unobservable: private Chinese investment and construction contracts, and any presence
  that leaves no official financing record.""")


if __name__ == "__main__":
    main()
