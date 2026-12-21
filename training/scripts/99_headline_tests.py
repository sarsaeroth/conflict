"""Training step 99: one test per designed claim from steps 03 to 13, corrected together (Benjamini-Hochberg).

Each claim enters as it was designed, with one exception that is marked: the two 'what follows' claims of step 03 enter with the starting level held fixed,
because the designed version measured drift back to normal (see the notebook, section 5.2).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

ART = Path(__file__).resolve().parents[1] / "artifacts"


def main() -> None:
    rows = []
    for c in pd.read_csv(ART / "selection_tests.csv").itertuples():
        rows.append(("who is chosen", f"{c.case}: {c.predictor}", c.b, c.p, ""))
    a = pd.read_csv(ART / "added_checks.csv")
    for c in a[a.check.str.contains("starting level held fixed")].itertuples():
        what = "UN voting distance" if "vote_distance" in c.check else "US share of trade"
        rows.append(("what follows", f"{c.case}: {what} over the next five years", c.b, c.p, "starting level held fixed, a correction made after the results"))
    t = pd.read_csv(ART / "protection_tests.csv").set_index("claim")
    for c in pd.read_csv(ART / "protection_headline.csv").itertuples():
        b = t.b.get(c.claim)
        if pd.isna(b):
            s = pd.read_csv(ART / "protection_shocks.csv")
            b = s[s.group.eq(c.claim) & s.window.eq("after the shock")].log_gap.iloc[0]
        rows.append(("protection or ideology", c.claim[3:], b, c.p, ""))
    t = pd.read_csv(ART / "attacked_tests.csv").dropna(subset=["p_holm"])
    for c in t.itertuples():
        rows.append(("after a rival attacks", f"{c.outcome}: {c.window}", c.b, c.p_shuffle, ""))
    t = pd.read_csv(ART / "programme_tests.csv").dropna(subset=["p_holm"])
    names = {"imet_officers": "IMET officers 1970-2009", "in_us": "trained in the US, 1999-2016", "norms_aim": "programmes with a norms aim, 1999-2016"}
    for c in t.itertuples():
        rows.append(("what follows", f"{names[c.trainees]}: UN voting distance over the next five years", c.b, c.p, ""))
    t = pd.read_csv(ART / "arms_tests.csv").dropna(subset=["p_holm"])
    for c in t.itertuples():
        rows.append(("arms", c.test[3:], c.b, c.p, ""))
    t = pd.read_csv(ART / "coup_tests.csv").dropna(subset=["p_holm"])
    for c in t.itertuples():
        rows.append(("coups", c.test[3:], c.b, c.p, ""))
    for name in ("cut_off_aspa_tests.csv", "cut_off_all_tests.csv"):
        for c in pd.read_csv(ART / name).dropna(subset=["p_holm"]).itertuples():
            rows.append(("training cut off", f"{c.test[3:]}: {'the 2003 cut in Latin America' if 'aspa' in name else 'every cut-off 1970-2009'}", c.b, c.p, ""))
    for c in pd.read_csv(ART / "instruments_follow_tests.csv").dropna(subset=["p_holm"]).itertuples():
        rows.append(("other instruments", f"{c.test[3:]} over the next five years, 1980-2009", c.b, c.p, ""))
    for c in pd.read_csv(ART / "instruments_substitution_tests.csv").dropna(subset=["p_holm"]).itertuples():
        rows.append(("other instruments", c.test[3:], c.b, c.p, ""))
    r = pd.DataFrame(rows, columns=["question", "claim", "effect", "p", "note"])
    r["p_adjusted"] = multipletests(r.p, method="fdr_bh")[1]
    r["p_any_dependence"] = multipletests(r.p, method="fdr_by")[1]  # Benjamini-Yekutieli: holds however the tests depend on each other
    r["survives"] = r.p_adjusted < .05
    r = r.sort_values("p")[["question", "claim", "effect", "p", "p_adjusted", "survives", "p_any_dependence", "note"]]
    r.round(4).to_csv(ART / "headline_tests_adjusted.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 95)
    print(r.round(4).drop(columns="note").to_string(index=False))
    print(len(r), "claims,", int(r.survives.sum()), "survive")


if __name__ == "__main__":
    main()
