"""Drafting step 22: can the test of step 23 tell a real link from countries resembling their neighbours? Made-up recruits on the real predictors; the recruit counts are not opened."""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bands as B

ROOT = Path(__file__).resolve().parents[1]
ART, N_SIM, N_NOISE = ROOT / "artifacts", 400, 499
CLAIMS = {"migrants": "log_migrants", "income": "log_income", "votes": "votes_like_russia", "war": "log_war_deaths", "visa": "visa_free"}


def predictors() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "data/processed/origin_predictors.csv")
    d = d[(d.population > 250_000) & ~d.iso3.isin(["PRK", "COD", "COG"])].copy()
    d["log_population"], d["log_income"], d["log_distance"] = np.log(d.population), np.log(d.income), np.log(d.distance_km)
    d["log_migrants"], d["unlisted"] = np.log(d.migrants_2020.fillna(500)), d.migrants_2020.isna().astype(float)
    d["log_war_deaths"] = np.log1p(d.war_deaths / d.population * 1e5)
    return d.dropna(subset=["log_income", "log_distance", "votes_like_russia", "lat"]).reset_index(drop=True)


def columns(claim: str) -> list[str]:
    return ["log_population", "log_distance", "unlisted", *CLAIMS.values()] + (["soviet"] if claim == "migrants" else [])


def sample(d: pd.DataFrame, claim: str) -> pd.DataFrame:
    return d if claim == "migrants" else d[d.soviet.eq(0)].reset_index(drop=True)


def design(d: pd.DataFrame, cols: list[str]) -> np.ndarray:
    X = d[cols].to_numpy(float)
    return np.c_[np.ones(len(d)), X - X.mean(0)]


def classes(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k = np.searchsorted(B.LOW, y, side="right") - 1
    return B.LOW[k].astype(float), B.HIGH[k]


def one(job) -> dict:
    claim, effect, share, seed = job
    rng = np.random.default_rng([2026, seed])
    d = sample(predictors(), claim)
    D = B.kilometres(d.lat.to_numpy(), d.lon.to_numpy())
    cols, x = [c for c in columns(claim) if c != CLAIMS[claim]], d[CLAIMS[claim]].to_numpy(float)
    Z = design(d, cols)
    # recruits grow with population to the power .7 and with migrants to the power .5; unexplained differences have a log standard deviation of 1.5, a share of it clustered on the map
    eta = 0.7 * (d.log_population - d.log_population.mean()) + effect * (x - x.mean())
    if claim != "migrants":
        eta = eta + 0.5 * (d.log_migrants - d.log_migrants.mean())
    eta = eta.to_numpy() + 1.5 * B.noise(share, 2000, D, 1, rng)[:, 0]
    mu = np.exp(eta + np.log(40) - np.median(eta))
    lo, hi = classes(rng.poisson(np.minimum(mu, 1e8)))
    r = B.score_test(x, Z, lo, hi, D, N_NOISE, rng)
    return {"claim": claim, "effect": effect, "clustered": share, "ordinary": 2 * norm.sf(abs(r["z"])) < 0.05, "against_noise": r["p"] < 0.05}


def main() -> None:
    d = predictors()
    print(len(d), "countries,", int(d.soviet.sum()), "former Soviet")
    # a standard size for measures that are not logarithms: .5 per standard deviation
    jobs = [(c, e, s, 1000 * i + j) for i, (c, e, s) in enumerate((c, e, s) for c in CLAIMS for e in [k * (1 if c in ("migrants", "income") else 1 / float(sample(d, c)[CLAIMS[c]].std())) for k in (0.0, 0.5, 0.75, 1.0)]
                                                                  for s in (0.0, 0.5, 0.9)) for j in range(N_SIM)]
    with ProcessPoolExecutor() as ex:
        r = pd.DataFrame(ex.map(one, jobs, chunksize=10))
    t = r.groupby(["claim", "effect", "clustered"])[["ordinary", "against_noise"]].mean().reset_index().round(4)
    t.to_csv(ART / "origins_trial.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
