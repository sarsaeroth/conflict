"""Trade step 01: does the Goldstein, Rivers and Tomz (2007) result reproduce?

Their claim: counting only formal members, GATT/WTO membership appears to do nothing for
trade (Rose 2004); counting everyone the agreement actually covered (colonies, de facto
and provisional participants as well as formal members), participation raised trade
substantially. This step re-estimates their Tables 1, 2 and 4 from their replication data
(data/raw/grt_io2007/, the authors' own archive) in Python and compares each coefficient
with the value printed in their Stata log.

Model: log imports of country 1 from country 2 on participation dummies and controls,
with year effects and, in the main specification, a fixed effect for every directed pair;
standard errors clustered on the directed pair (as Stata's areg does it).

Writes artifacts/grt_replication.csv, grt_effects.csv.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, ART = ROOT / "data" / "raw" / "grt_io2007" / "unpacked", ROOT / "artifacts"
FORMAL, NMP = {"wto", "art33", "orig", "art26:5"}, {"col", "df", "prov"}
CONTROLS = ["ptarecip", "ptanonrecip", "gsp", "currencyunion", "colorbit", "gdp"]
GEO = ["distance", "share_language", "share_border", "landlocked", "island", "land_area"]
ROUNDS = [(0, 1949), (1949, 1951), (1951, 1956), (1956, 1961), (1961, 1967), (1967, 1979), (1979, 1994), (1994, 9999)]
# values printed in the authors' log (GRT_IO_2007.log), for comparison
PUBLISHED = {"t1_c1": {"gattFF": -0.07, "gattFO": -0.21, "ptarecip": 0.33, "gdp": 0.77, "distance": -0.71},
             "t1_c2": {"gattFF": 0.07, "gattFO": -0.02, "ptarecip": 0.35, "currencyunion": 0.49, "colorbit": 0.88, "gdp": 0.67},
             "t2_c1": {"gattFF": 0.34, "gattNN": 0.45, "gattFN": 0.38, "gattFO": 0.20, "gattNO": 0.17},
             "t2_c2": {"gattPP": 0.35, "gattPO": 0.20},
             "t4": {"gattPP_round1": 0.86, "gattPP_round2": 0.58, "gattPP_round3": 0.66, "gattPP_round4": 0.48, "gattPP_round5": 0.33,
                    "gattPP_round6": 0.23, "gattPP_round7": 0.21, "gattPP_round8": 0.10, "gattPO_round1": 0.15}}


def load() -> pd.DataFrame:
    if not (RAW / "GRT_IO_2007.dta").exists():           # the repo tracks the authors' zip; unpack the data file on first run
        with zipfile.ZipFile(RAW.parent / "grt_io2007.zip") as z:
            member = next(n for n in z.namelist() if n.endswith("GRT_IO_2007.dta"))
            RAW.mkdir(exist_ok=True)
            (RAW / "GRT_IO_2007.dta").write_bytes(z.read(member))
    d = pd.read_stata(RAW / "GRT_IO_2007.dta", convert_categoricals=False)
    f1, f2, n1, n2 = d["gatt_1"].isin(FORMAL), d["gatt_2"].isin(FORMAL), d["gatt_1"].isin(NMP), d["gatt_2"].isin(NMP)
    p1, p2 = d["gatt_1"] != "out", d["gatt_2"] != "out"
    d["gattPP"], d["gattPO"] = (p1 & p2).astype(float), (p1 ^ p2).astype(float)
    d["gattFF"], d["gattNN"] = (f1 & f2).astype(float), (n1 & n2).astype(float)
    d["gattFN"] = ((f1 & n2) | (n1 & f2)).astype(float)
    d["gattFO"] = ((f1 & ~p2) | (~p1 & f2)).astype(float)
    d["gattNO"] = ((n1 & ~p2) | (~p1 & n2)).astype(float)
    for k, (a, b) in enumerate(ROUNDS, 1):
        r = (d["year"] >= a) & (d["year"] < b)
        d[f"gattPP_round{k}"], d[f"gattPO_round{k}"] = d["gattPP"] * r, d["gattPO"] * r
    return d


def absorb_fit(d: pd.DataFrame, y: str, xs: list[str], absorb: str, other_fe: str | None) -> pd.DataFrame:
    """OLS of y on xs with one absorbed fixed effect and (optionally) dummies for another; clustered on the directed pair."""
    X = d[xs].to_numpy(float)
    if other_fe:
        X = np.column_stack([X, pd.get_dummies(d[other_fe], drop_first=True).to_numpy(float)])
    yv = d[y].to_numpy(float)
    g = pd.factorize(d[absorb])[0]
    cnt = np.bincount(g)
    Xd = X - (np.column_stack([np.bincount(g, X[:, j]) for j in range(X.shape[1])]) / cnt[:, None])[g]
    yd = yv - (np.bincount(g, yv) / cnt)[g]
    XtX_inv = np.linalg.pinv(Xd.T @ Xd)
    b = XtX_inv @ (Xd.T @ yd)
    e = yd - Xd @ b
    cl = pd.factorize(d["directed_dyad_id"])[0]
    S = np.column_stack([np.bincount(cl, Xd[:, j] * e) for j in range(Xd.shape[1])])
    n, k, G = len(yd), Xd.shape[1] + len(cnt), cl.max() + 1
    # Stata's areg with cluster(): absorbed effects count towards k unless they are nested in the clusters
    k_adj = Xd.shape[1] + 1 if absorb == "directed_dyad_id" else k
    V = XtX_inv @ (S.T @ S) @ XtX_inv * (G / (G - 1)) * ((n - 1) / (n - k_adj))
    out = pd.DataFrame({"variable": xs, "coef": b[:len(xs)], "se": np.sqrt(np.diag(V))[:len(xs)]})
    out["n"], out["pairs"], out["r2"] = n, G, 1 - (e @ e) / ((yv - yv.mean()) @ (yv - yv.mean()))
    return out


def main() -> None:
    d = load()
    specs = {"t1_c1": ("Table 1 col 1: formal members only, year effects", ["gattFF", "gattFO"] + CONTROLS + GEO, "year", None),
             "t1_c2": ("Table 1 col 2: formal members only, pair and year effects", ["gattFF", "gattFO"] + CONTROLS, "directed_dyad_id", "year"),
             "t2_c1": ("Table 2 col 1: five kinds of participation, pair and year effects", ["gattFF", "gattNN", "gattFN", "gattFO", "gattNO"] + CONTROLS, "directed_dyad_id", "year"),
             "t2_c2": ("Table 2 col 2: any participation, pair and year effects", ["gattPP", "gattPO"] + CONTROLS, "directed_dyad_id", "year"),
             "t4": ("Table 4: participation by negotiating round, pair and year effects",
                    [f"gattPP_round{k}" for k in range(1, 9)] + [f"gattPO_round{k}" for k in range(1, 9)] + CONTROLS, "directed_dyad_id", "year")}
    res = []
    for key, (label, xs, absorb, other) in specs.items():
        r = absorb_fit(d, "imports", xs, absorb, other)
        r.insert(0, "table", label)
        r["published_coef"] = r["variable"].map(PUBLISHED.get(key, {}))
        res.append(r)
    t = pd.concat(res, ignore_index=True)
    t["matches_published_to_2dp"] = np.where(t["published_coef"].notna(), (t["coef"].round(2) - t["published_coef"]).abs() < 0.011, None)
    t.to_csv(ART / "grt_replication.csv", index=False)
    print(t[t["variable"].str.startswith("gatt")].round(3).to_string(index=False))
    eff = t[t["variable"].str.startswith("gatt") & t["table"].str.startswith(("Table 2", "Table 4"))].copy()
    eff["rise_in_trade_pct"] = 100 * (np.exp(eff["coef"]) - 1)
    eff["ci_low_pct"], eff["ci_high_pct"] = 100 * (np.exp(eff["coef"] - 1.96 * eff["se"]) - 1), 100 * (np.exp(eff["coef"] + 1.96 * eff["se"]) - 1)
    eff[["table", "variable", "rise_in_trade_pct", "ci_low_pct", "ci_high_pct", "n"]].to_csv(ART / "grt_effects.csv", index=False)
    print("\n" + eff[["table", "variable", "rise_in_trade_pct", "ci_low_pct", "ci_high_pct"]].round(0).to_string(index=False))
    chk = t[t["published_coef"].notna()]
    print(f"\n{int(chk['matches_published_to_2dp'].sum())} of {len(chk)} coefficients checked against the authors' log match to two decimals")
    print("""
Caveats
- Coverage: the authors' data, 1946-2004 (2004 is thin); 163 countries; only pairs with
  recorded positive imports enter (zeros and missing flows are dropped by the log).
- Coding: participation status is the authors' own; nothing here tests it.
- Unobservable: a pair fixed effect removes what is constant in a pair, not the reasons a
  country chose to join when it did (step 03 looks at trade before joining).""")


if __name__ == "__main__":
    main()
