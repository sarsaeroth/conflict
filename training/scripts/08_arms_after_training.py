"""Training step 08: do arms purchases from the United States follow its training? (design in conflict-zdj.9.7)

A supplier's share of a state's arms imports over five years (SIPRI trend-indicator values), from the five years ending at t to the five years after, on trainees at t,
with the starting share, country and year held fixed.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
REPO, ART = ROOT.parent, ROOT / "artifacts"
NAMES = {"Bosnia-Herzegovina": "BIH", "Brunei": "BRN", "Cabo Verde": "CPV", "Congo": "COG", "Cote d'Ivoire": "CIV", "Czechia": "CZE", "DR Congo": "COD", "Iran": "IRN", "Laos": "LAO",
         "Moldova": "MDA", "North Korea": "PRK", "North Macedonia": "MKD", "Russia": "RUS", "Saint Vincent": "VCT", "South Korea": "KOR", "Syria": "SYR", "Taiwan": "TWN",
         "Tanzania": "TZA", "Turkiye": "TUR", "United States": "USA", "Venezuela": "VEN", "Viet Nam": "VNM", "Yemen": "YEM", "eSwatini": "SWZ", "Bolivia": "BOL", "Gambia": "GMB",
         "Bahamas": "BHS", "Kosovo": "XKX", "Palestine": "PSE", "Timor-Leste": "TLS", "Kyrgyzstan": "KGZ", "Micronesia": "FSM", "Serbia": "SRB", "Montenegro": "MNE", "South Sudan": "SSD",
         "Myanmar": "MMR", "Libya": "LBY", "Germany": "DEU", "Sudan": "SDN", "Ethiopia": "ETH"}


def deliveries() -> pd.DataFrame:
    """Country by year: trend-indicator values delivered by all suppliers and by each of three."""
    c = pd.read_csv(REPO / "trade/data/raw/cepii_gravity/unpacked/Countries_V202211.csv")
    iso = dict(zip(c.country, c.iso3)) | NAMES
    parts = []
    for name in ("all", "us", "russia", "china"):
        text = (ROOT / f"data/raw/sipri_arms/deliveries_{name}.csv").read_text(encoding="utf-8")
        d = pd.read_csv(io.StringIO(text[text.index("Recipient,"):]))
        d = d[~d.Recipient.str.contains(r"\*|^Total|^unknown", regex=True)]
        d = d.melt(id_vars="Recipient", value_vars=[y for y in d.columns if y.isdigit()], var_name="year", value_name=name)
        d["iso3"] = d.Recipient.map(iso)
        parts.append(d.dropna(subset=["iso3"]).assign(year=lambda x: x.year.astype(int)).groupby(["iso3", "year"])[name].sum().fillna(0))
    return pd.concat(parts, axis=1).fillna(0).reset_index()


def shares(a: pd.DataFrame) -> pd.DataFrame:
    """For each country and year t: each supplier's share of imports in t-9..t-5, t-4..t and t+1..t+5."""
    grid = pd.MultiIndex.from_product([sorted(a.iso3.unique()), range(1950, 2025)], names=["iso3", "year"])
    a = a.set_index(["iso3", "year"]).reindex(grid, fill_value=0).reset_index()
    out = a[["iso3", "year"]].copy()
    g = a.groupby("iso3")
    for col in ("all", "us", "russia", "china"):
        now = g[col].transform(lambda s: s.rolling(5).sum())  # t-4..t
        a[f"{col}_now"], a[f"{col}_next"], a[f"{col}_before"] = now, now.groupby(a.iso3).shift(-5), now.groupby(a.iso3).shift(5)
    for col in ("us", "russia", "china"):
        for w in ("now", "next", "before"):
            out[f"{col}_{w}"] = (a[f"{col}_{w}"] / a[f"all_{w}"]).where(a[f"all_{w}"] > 0).clip(0, 1)
    return out


def test(d: pd.DataFrame, x: str, supplier: str, label: str) -> list[tuple]:
    rows = []
    for name, start, end in (("next five years", "now", "next"), ("five years before (check)", "before", "now")):
        k = d.assign(change=d[f"{supplier}_{end}"] - d[f"{supplier}_{start}"], level=d[f"{supplier}_{start}"]).dropna(subset=["change", "level", x])
        k = k.assign(x=(k[x] - k[x].mean()) / k[x].std())
        m = smf.ols("change ~ x + level + C(iso3) + C(year)", k).fit(cov_type="cluster", cov_kwds={"groups": k.iso3.astype("category").cat.codes.to_numpy()})
        rows.append((label, name, m.params["x"], m.bse["x"], m.pvalues["x"], int(m.nobs), k.iso3.nunique(), float(k.level.mean())))
    return rows


def main() -> None:
    codes = __import__("02_panel").codes()
    rival = __import__("05_attacked").rival
    s = shares(deliveries())
    i = pd.read_csv(ROOT / "data/raw/imet_1970_2009/imet.csv", usecols=["ccode", "year", "numberstudents"], low_memory=False)
    i = i[[not rival(c, y) and not (c in (645, 700) and y >= 2002) for c, y in zip(i.ccode, i.year)]]
    i = i.assign(iso3=i.ccode.map(codes), officers=np.log1p(i.numberstudents)).merge(s, on=["iso3", "year"], how="left")
    t = pd.read_stata(ROOT / "data/raw/train_the_world/traintheworld.tab")
    t = t[t.year.between(1999, 2018) & t.NATOAndOthers.eq(0) & t.regforce.eq(1) & t.iraqaf.eq(0) & t.threat.eq(0)].dropna(subset=["log_trainees"])
    t = t.assign(iso3=t.ccode.astype(int).map(codes), year=t.year.astype(int)).merge(s, on=["iso3", "year"], how="left")
    print("training countries with no arms row at all:", sorted(set(i.iso3.dropna()) - set(s.iso3))[:40])
    rows = test(i, "officers", "us", "R1 IMET officers 1970-2009: US share") + test(t, "log_trainees", "us", "R2 all trainees 1999-2018: US share") + test(i, "officers", "russia", "R3 IMET officers 1970-2009: Soviet or Russian share")
    rows += test(i, "officers", "china", "IMET officers 1970-2009: Chinese share") + test(t, "log_trainees", "russia", "all trainees 1999-2018: Russian share") + test(t, "log_trainees", "china", "all trainees 1999-2018: Chinese share")
    # Added after the results: the share was already moving before the training, so hold that earlier movement fixed as well
    for d, x, supplier, label in ((i, "officers", "us", "IMET officers: US share"), (t, "log_trainees", "us", "all trainees: US share"), (i, "officers", "russia", "IMET officers: Soviet or Russian share")):
        k = d.assign(change=d[f"{supplier}_next"] - d[f"{supplier}_now"], level=d[f"{supplier}_now"], earlier=d[f"{supplier}_now"] - d[f"{supplier}_before"]).dropna(subset=["change", "level", "earlier", x])
        k = k.assign(x=(k[x] - k[x].mean()) / k[x].std())
        m = smf.ols("change ~ x + level + earlier + C(iso3) + C(year)", k).fit(cov_type="cluster", cov_kwds={"groups": k.iso3.astype("category").cat.codes.to_numpy()})
        rows.append((label, "next five years, earlier movement held fixed (added after results)", m.params["x"], m.bse["x"], m.pvalues["x"], int(m.nobs), k.iso3.nunique(), float(k.level.mean())))
    r = pd.DataFrame(rows, columns=["test", "window", "b", "se", "p", "country_years", "countries", "mean_starting_share"])
    head = r[r.test.str.match("R[123]") & r.window.eq("next five years")].index
    r.loc[head, "p_holm"] = multipletests(r.loc[head, "p"], method="holm")[1]
    r.round(4).to_csv(ART / "arms_tests.csv", index=False)
    pd.set_option("display.width", 250)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
