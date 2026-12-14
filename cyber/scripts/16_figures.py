"""Figures for the P1 notebook. One plot per file; shares on a fixed 0-1 axis."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
sns.set_theme(context="notebook", style="whitegrid")
BLUE, RED, GREY = "#2a6f97", "#bc4749", "#9a9a9a"


def pv(p: float) -> str:
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"


def grouped(labels, series, title, ylabel, fname, note=None) -> None:
    """Grouped bars; series = [(legend, values, colour)]."""
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x, w = np.arange(len(labels)), 0.8 / len(series)
    for i, (name, vals, col) in enumerate(series):
        bars = ax.bar(x + (i - (len(series) - 1) / 2) * w, vals, w, label=name, color=col)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.0%}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False)
    if note:
        ax.text(0, -0.3, note, transform=ax.transAxes, fontsize=8.5, color="#444")
    fig.savefig(ART / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rb = pd.read_csv(ART / "robustness.csv")

    def r(check, dataset, spec, outcome, g1=None):
        m = rb[(rb.check == check) & (rb.dataset == dataset) & (rb.spec == spec) & (rb.outcome == outcome)]
        return (m[m.group_1 == g1] if g1 else m).iloc[0]

    # 1. severity matching by gap length (DCID as recorded)
    t = pd.read_csv(ART / "timing_matching_by_gap.csv")
    t = t[(t.dataset == "DCID") & (t.gap != "all over 30 days")]
    grouped([f"{g}\n(n={n})" for g, n in zip(t.gap, t.n_pairs)],
            [("Observed", t.matching.to_numpy(), BLUE), ("Expected by chance", t.null.to_numpy(), GREY)],
            "DCID: severity matching by time between incidents", "Share of pairs with equal severity",
            "fig_matching_by_gap.png", "Same-day pairs are mostly one operation recorded more than once.")

    # 2. severity dynamics after cleaning
    specs = [("DCID\ncampaigns collapsed", "R1 split campaigns", "DCID", "campaigns collapsed"),
             ("EuRepoC\nprecise dates", "R6 date precision", "EuRepoC", "date known to month or better")]
    labels, obs, exp = [], [], []
    for lab, check, ds, spec in specs:
        for out in ("matching", "escalation"):
            row = r(check, ds, spec, out)
            labels.append(f"{out.capitalize()}\n{lab}"); obs.append(row.rate_1); exp.append(row.rate_2)
    grouped(labels, [("Observed", obs, BLUE), ("Expected by chance", exp, GREY)],
            "Severity of the next incident, after cleaning", "Share of consecutive pairs", "fig_severity_dynamics.png")

    # 3. which operations get answered
    a = r("R1 split campaigns", "DCID", "campaigns collapsed", "next_is_reply", "coercive")
    b = r("R6 date precision", "EuRepoC", "date known to month or better", "next_is_reply", "coercive")
    c = r("R4 by incident", "EuRepoC", "one row per incident", "responded")
    grouped([f"Next incident is a reply\nDCID ({pv(a.p)})", f"Next incident is a reply\nEuRepoC ({pv(b.p)})",
             f"Victim responds politically\nEuRepoC ({pv(c.p)})"],
            [("Coercive", [a.rate_1, b.rate_1, c.rate_1], RED), ("Espionage", [a.rate_2, b.rate_2, c.rate_2], BLUE)],
            "Operations meant to be noticed are the ones that get answered", "Share of incidents", "fig_answered_by_kind.png")

    # 4. cross-domain, 90 days, target replies, whole-period null
    x = pd.read_csv(ART / "cross_domain_by_kind.csv")
    x = x[(x.window_days == 90) & (x.follow_up_by == "target") & (x.null_shift == "span") & (x.cyber_kind != "all cyber")]
    order = [("coercive", "cyber -> military", "Coercive cyber\nthen military"), ("coercive", "military -> cyber", "Military\nthen coercive cyber"),
             ("espionage", "cyber -> military", "Espionage\nthen military"), ("espionage", "military -> cyber", "Military\nthen espionage")]
    rows = [x[(x.cyber_kind == k) & (x.sequence == s)].iloc[0] for k, s, _ in order]
    grouped([f"{o[2]}\n({pv(row.p_one_sided)})" for o, row in zip(order, rows)],
            [("Observed", [row.observed for row in rows], BLUE), ("Expected by chance", [row.null for row in rows], GREY)],
            "Cyber and military action within 90 days, 2000-2014", "Share of incidents followed by the other kind",
            "fig_cross_domain.png", "Follow-up by the target of the first action. DCID and COW militarized-dispute incidents.")

    # 5. offline conflict and disputes
    d = pd.read_csv(ART / "cyber_during_disputes.csv").set_index("cyber_kind")
    off = r("R4 by incident", "EuRepoC", "one row per incident", "offline")
    grouped(["Starts during a militarized dispute\nDCID, 2000-2014", "Tied to an offline conflict\nEuRepoC, 2003-2025"],
            [("Coercive", [d.loc["coercive", "share_during_dispute"], off.rate_1], RED),
             ("Espionage", [d.loc["espionage", "share_during_dispute"], off.rate_2], BLUE)],
            "Coercive operations travel with military conflict; espionage does not", "Share of incidents", "fig_conflict_link.png")

    # 6. targeting, one row per incident
    spec = importlib.util.spec_from_file_location("tg", ROOT / "scripts" / "13_targeting.py")
    tg = importlib.util.module_from_spec(spec); spec.loader.exec_module(tg)
    e = tg.load_eurepoc().dropna(subset=["kind"])
    rank = {"military": 0, "defense industry": 1, "civilian government": 2, "other": 3}
    inc = e.assign(o=e["group"].map(rank)).sort_values("o").groupby("incident_id").agg(group=("group", "first"), kind=("kind", "first"))
    g = inc.groupby("group")["kind"].agg(n="size", espionage=lambda s: (s == "espionage").mean()).reindex(tg.ORDER)
    g.to_csv(ART / "targeting_by_incident.csv")
    grouped([f"{k.capitalize()}\n(n={int(n)})" for k, n in zip(g.index, g.n)],
            [("Espionage", g.espionage.to_numpy(), BLUE), ("Coercive", 1 - g.espionage.to_numpy(), RED)],
            "EuRepoC: what each kind of target is hit with", "Share of incidents", "fig_targeting.png")
    print("wrote", sorted(p.name for p in ART.glob("fig_*.png")))


if __name__ == "__main__":
    main()
