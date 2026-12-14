"""Do reactions to a cyber operation show up outside the dyad it happened in?

Every other test here looks inside one pair of states. Following the action-reaction
framing in Nieman et al., "An International Game of Risk", this asks whether an operation
by A against B is followed within 90 days by activity elsewhere:

  redirected reply   B starts an operation against some state other than A
  pile-on            some state other than A starts an operation against B
  attacker moves on  A starts an operation against some state other than B

Null: each state's series of follow-up operations is shifted in time by a random amount,
either around the whole period or only within its calendar year. The within-year shift
keeps the long-run growth in recorded incidents and each state's busy years, so it is the
stricter test, as in script 10.

DCID covers rival pairs only, so most states there have few other partners; EuRepoC is the
better test. EuRepoC uses precisely dated incidents.

Reads data/processed/dcid_campaigns.csv and eurepoc_incidents.csv.
Writes artifacts/across_dyads.csv.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
ov = importlib.import_module("19_overlap_reply_window")

ART = Path(__file__).resolve().parents[1] / "artifacts"
WINDOW = 90
N_PERM = 2_000
# name: (which state of the trigger the follow-ups belong to, its role in them, the trigger state to exclude)
TESTS = {"redirected reply": ("target", "actor", "actor"),
         "pile-on": ("target", "target", "actor"),
         "attacker moves on": ("actor", "actor", "target")}


def shift(t: np.ndarray, how: str, lo: int, hi: int, year_start: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if how == "span":
        return lo + (t - lo + rng.integers(0, hi - lo + 1)) % (hi - lo + 1)
    i = np.searchsorted(year_start, t, "right") - 1
    start, length = year_start[i], year_start[i + 1] - year_start[i]
    return start + (t - start + rng.integers(0, 366)) % length


def count(f: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.searchsorted(f, t + WINDOW, "right") - np.searchsorted(f, t, "right")


def run(df: pd.DataFrame, dataset: str, kind: str | None, rng: np.random.Generator) -> list[dict]:
    """Triggers of one kind (or all); follow-ups of any kind. Rates are over the triggers."""
    df = df.dropna(subset=["actor", "target", "date"]).copy()
    day0 = pd.Timestamp(f"{df['date'].dt.year.min()}-01-01")
    df["t"] = (df["date"] - day0).dt.days
    years = range(df["date"].dt.year.min(), df["date"].dt.year.max() + 2)
    year_start = np.array([(pd.Timestamp(f"{y}-01-01") - day0).days for y in years])
    lo, hi = 0, int(year_start[-1] - 1)
    trig_all = df if kind is None else df[df["kind"] == kind]
    rows = []
    for name, (owner, role, excl) in TESTS.items():
        other = "target" if role == "actor" else "actor"
        blocks = []  # per state: trigger times, the partner to exclude, its follow-up times and their partners
        for state, trig in trig_all.groupby(owner):
            fol = df[df[role] == state]
            if not fol.empty:
                blocks.append((trig["t"].to_numpy(), trig[excl].to_numpy(), fol["t"].to_numpy(), fol[other].to_numpy()))

        def hits(shifted: list[np.ndarray] | None) -> int:
            total = 0
            for k, (t, ex, f, partner) in enumerate(blocks):
                f = f if shifted is None else shifted[k]
                n = count(np.sort(f), t)
                for p in np.unique(ex):
                    m = ex == p
                    n[m] -= count(np.sort(f[partner == p]), t[m])
                total += int((n > 0).sum())
            return total

        obs = hits(None) / len(trig_all)
        for how in ("span", "year"):
            sims = np.array([hits([shift(b[2], how, lo, hi, year_start, rng) for b in blocks]) / len(trig_all)
                             for _ in range(N_PERM)])
            rows.append({"dataset": dataset, "triggers": kind or "all", "follow_up": name, "window_days": WINDOW,
                         "null_shift": how, "n_triggers": len(trig_all), "observed": obs, "null": sims.mean(),
                         "p_one_sided": (np.sum(sims >= obs) + 1) / (N_PERM + 1)})
    return rows


def main() -> None:
    rng = np.random.default_rng(2026)
    d, e = ov.dcid(), ov.eurepoc()
    e = e[~e["date_year_only"]]
    rows = []
    for dataset, df in (("DCID campaigns", d), ("EuRepoC precise dates", e)):
        for kind in (None, "coercive", "espionage"):
            rows += run(df, dataset, kind, rng)
    out = pd.DataFrame(rows)
    out.to_csv(ART / "across_dyads.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
