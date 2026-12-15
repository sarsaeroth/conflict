"""Markets step 14: on the same questions, did a prediction market forecast better than a poll?

Reads the Good Judgment Project forecasts from step 13. Both sources are scored on the same
questions at the same moment, so differences between questions cancel out.

Main test: the Brier score (squared error; lower is better) of the market minus that of the
poll, a week after a question opened. That moment does not depend on the outcome; the moments
counted back from the close do, and are reported for comparison. The p-value flips the sign of
each question's difference at random (10,000 draws). Intervals are a bootstrap over questions.

Also reported: each source against a base rate (the share of the OTHER questions in the group
that resolved yes); superforecasters (picked for doing well in earlier seasons) against
everyone else and against the market; and a sharpened poll, which doubles
the log-odds of the average, since averages of many people are known to be too timid. The factor
of two was set in advance, not fitted.

Writes artifacts/gjp_market_against_poll.csv, gjp_calibration.csv, fig_gjp_market_against_poll.png.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC, ART = ROOT / "data" / "processed", ROOT / "artifacts"
N_PERM, N_BOOT = 10_000, 10_000
POINTS = ["a week after opening", "30 days before close", "7 days before close", "1 day before close"]
GROUPS = ["conflict", "leader exit", "other", "all questions"]


def sharpen(p: pd.Series) -> pd.Series:
    p = p.clip(0.005, 0.995)
    return p ** 2 / (p ** 2 + (1 - p) ** 2)


def compare(a: pd.Series, b: pd.Series, y: pd.Series, rng: np.random.Generator) -> dict:
    """Brier of a minus Brier of b on the same questions; below zero means a forecast better."""
    d = ((a - y) ** 2 - (b - y) ** 2).to_numpy()
    observed = d.mean()
    null = (rng.choice([-1.0, 1.0], size=(N_PERM, len(d))) * d).mean(axis=1)
    boot = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
    return {"questions": len(d), "resolved_yes": int(y.sum()), "brier_first": ((a - y) ** 2).mean(), "brier_second": ((b - y) ** 2).mean(), "difference": observed,
            "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5), "p": (1 + (np.abs(null) >= abs(observed) - 1e-12).sum()) / (N_PERM + 1)}


def main() -> None:
    f = pd.read_csv(PROC / "gjp_forecasts.csv")
    f["group"] = np.where(f["kind"] == "other", "other", np.where(f["kind"] == "leader exit or coup", "leader exit", "conflict"))
    rng = np.random.default_rng(2026)
    rows, bins = [], []
    for point in POINTS:
        for group in GROUPS:
            g = f if group == "all questions" else f[f["group"] == group]
            g = g.rename(columns={f"market, ordinary, {point}": "market", f"poll, ordinary, {point}": "poll", f"poll, super, {point}": "superforecaster poll"})
            g = g.assign(**{"sharpened poll": sharpen(g["poll"])})
            for first, second in (("market", "poll"), ("market", "sharpened poll"), ("market", "base rate"), ("poll", "base rate"), ("superforecaster poll", "poll"), ("superforecaster poll", "market")):
                used = g.dropna(subset=[first, second] if first == "superforecaster poll" else ["market", "poll"]).copy()
                used["base rate"] = (used["resolved_yes"].sum() - used["resolved_yes"]) / (len(used) - 1)
                rows.append({"at": point, "questions_about": group, "first": first, "second": second} | compare(used[first], used[second], used["resolved_yes"], rng))
        g = f.dropna(subset=[f"market, ordinary, {point}", f"poll, ordinary, {point}"])
        for source in ("market", "poll"):
            p = g[f"{source}, ordinary, {point}"]
            b = g.groupby(pd.cut(p, [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001], right=False), observed=True).agg(questions=("resolved_yes", "size"), mean_forecast=(p.name, "mean"), resolved_yes_share=("resolved_yes", "mean")).reset_index(names="forecast_range")
            bins.append(b.assign(at=point, source=source))
    t = pd.DataFrame(rows)
    t.to_csv(ART / "gjp_market_against_poll.csv", index=False)
    pd.concat(bins).to_csv(ART / "gjp_calibration.csv", index=False)

    main_rows = t[(t["at"] == POINTS[0])]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for i, group in enumerate(GROUPS):
        s = main_rows[main_rows["questions_about"] == group].set_index(["first", "second"])
        for label, value, color, marker in (("base rate", s.loc[("market", "base rate"), "brier_second"], "#9a9a9a", "|"),
                                            ("market", s.loc[("market", "poll"), "brier_first"], "#2a6f97", "o"),
                                            ("poll, plain average", s.loc[("market", "poll"), "brier_second"], "#bc4749", "o"),
                                            ("superforecaster poll", s.loc[("superforecaster poll", "market"), "brier_first"], "#e0a030", "o")):
            ax.scatter(value, i, color=color, marker=marker, s=160 if marker == "|" else 45, label=label if i == 0 else None, zorder=3)
    n = [int(main_rows[(main_rows["questions_about"] == g) & (main_rows["second"] == "sharpened poll")]["questions"].iloc[0]) for g in GROUPS]
    ax.set_yticks(range(len(GROUPS)), [f"{g} ({k})" for g, k in zip(GROUPS, n)])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.25)
    ax.set_xlabel("Brier score a week after opening (0 is perfect, 0.25 is always saying 50%)")
    ax.set_title("Same questions, market against poll, 2012-2015", fontsize=10)
    ax.grid(axis="x", color="#e5e5e5")
    ax.legend(fontsize=8, loc="lower left")
    fig.savefig(ART / "fig_gjp_market_against_poll.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(t.round(3).to_string(index=False))
    print("""
Caveats
- Coverage: one research project, 2011-2015, with play stakes: winnings were points and standing.
  Questions were picked by the sponsor to be uncertain, and few conflict questions resolved yes.
  Market prices exist from mid-2012 only. Questions on one crisis (Syria, the South and East China
  Seas) are not independent, so the p-values are somewhat too small.
- Coding: conflict questions were picked by hand from the wording by someone who could see the
  outcomes. Conditional questions and questions with more than two answers are left out.
- Unobservable: people were assigned to polls or markets in broad terms, but those who stayed
  active may differ. The last trade in a quiet market can be days old. Moments counted back
  from the close depend on the outcome, because a 'yes' closes a question early.""")


if __name__ == "__main__":
    main()
