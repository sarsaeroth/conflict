"""Does partial.py reproduce Nieman's published results?

1. The simulation in Nieman (2018), table 1: 2,000 observations, every true coefficient 1 (200 draws here, 1,000 there).
2. Nieman (2015), table 4: Fearon and Laitin's civil wars by strategic probit with partial observability (log likelihood -477.849).
Writes artifacts/checks.csv.
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

import partial

HERE = Path(__file__).resolve().parent
FILE = HERE / "data" / "raw" / "nieman2015" / "Fearon_Laitin_2003.dta"
SHA = "f48816fe204efea1976490662c80fbc7e9979f3b5a1715b75f5975e1d5eb7066"
TABLE4 = {"no_act gdpenl": .2076859, "no_act polity2l": -.0118872, "no_act instab": -.2195339, "no_act const": 6.246977, "act_caught lpopl1": .4132725, "act_caught lmtnest": .3133189, "act_caught Oil": 1.467188,
          "act_caught ethfrac": .3082676, "act_caught relfrac": .2716171, "act_caught warl": -1.682225, "act_hidden const": 4.474358, "caught gdpenl": .0220794, "caught Oil": -.0984345, "caught nwstate": 2.515823,
          "caught instab": .3420697, "caught ncontig": .4997341, "caught warl": .2734912, "caught const": -.7681555}  # from the authors' log file


def monte_carlo(rows: list) -> None:
    rng, est = np.random.default_rng(2026), []
    one = np.ones((2000, 1))
    for i in range(200):
        xl, xr, xb, xc = rng.uniform(-2, 2, (4, 2000))
        X = [xl[:, None], np.c_[xr, xc], one * 0, np.c_[xb, xc]]
        P, _, _ = partial.parts("strategic", "logit", X, np.array([1, 1, 1, 0, 1, 1.]))
        y = (rng.random(2000) < P).astype(int)
        X = [X[0], X[1], X[3]]
        Z = [X[0], X[1], np.zeros((2000, 0)), X[2]]
        est.append(partial.fit("strategic", Z, y, starts=2)["b"])
    e = np.array(est)
    for j, (n, pub) in enumerate((("A, no act", .966), ("A, act and caught", 1.002), ("A, common", .976), ("B", .999), ("B, common", 1.054))):
        rows.append(("2018 simulation", n, 1.0, pub, e[:, j].mean(), e[:, j].std(ddof=1)))


def civil_wars(rows: list) -> None:
    if not FILE.exists():
        urllib.request.urlretrieve("https://dataverse.harvard.edu/api/access/datafile/2529547?format=original", FILE)
    assert hashlib.sha256(FILE.read_bytes()).hexdigest() == SHA
    d = pd.read_stata(FILE, convert_categoricals=False)
    d["onset"] = d.onset.replace(4, 1)
    d["const"] = 1.0
    names = [["gdpenl", "polity2l", "instab", "const"], ["lpopl1", "lmtnest", "Oil", "ethfrac", "relfrac", "warl"], ["const"], ["gdpenl", "Oil", "nwstate", "instab", "ncontig", "warl", "const"]]
    d = d.dropna(subset=["onset", *{v for e in names for v in e}])
    y, X = d.onset.to_numpy(int), [d[e].to_numpy(float) for e in names]
    labels = [f"{q} {v}" for q, e in zip(partial.EQUATIONS["strategic"], names) for v in e]
    f = partial.fit("strategic", X, y, link="probit", first=[TABLE4[x] for x in labels], starts=1)
    print(f"Fearon and Laitin: n {len(y)}, wars {y.sum()}, log likelihood {f['ll']:.5f} (published -477.84942)")
    rows.append(("2015 civil wars", "log likelihood", np.nan, -477.84942, f["ll"], np.nan))
    rows += [("2015 civil wars", x, np.nan, TABLE4[x], b, e) for x, b, e in zip(labels, f["b"], f["se_plain"])]
    peaks, rng = {}, np.random.default_rng(2026)
    for _ in range(60):
        g = partial.fit("strategic", X, y, link="probit", first=rng.normal(0, 1, 18), starts=1)
        if np.abs(g["b"]).max() < 100 and g["sound"]:
            peaks[round(g["ll"], 2)] = g
    for ll in sorted(peaks, reverse=True)[:5]:
        g = peaks[ll]
        print(f"  separate answer at {ll}: income in the rebels' equation {g['b'][0]:.2f} (se {g['se_plain'][0]:.2f}), in the government's {g['b'][11]:.2f} (se {g['se_plain'][11]:.2f})")
        rows += [(f"2015 civil wars, other answer at {ll}", labels[j], np.nan, TABLE4[labels[j]], g["b"][j], g["se_plain"][j]) for j in (0, 11)]


def main() -> None:
    rows: list = []
    monte_carlo(rows)
    civil_wars(rows)
    t = pd.DataFrame(rows, columns=["check", "coefficient", "truth", "published", "ours", "ours_sd_or_se"])
    t.round(4).to_csv(HERE / "artifacts" / "checks.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
