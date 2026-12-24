"""Tests H4 to H7: do tax changes pass into prices more where people buy or look up goods online, and do price
gaps close where looking-up rose with buying held fixed (design fixed in conflict-zdj.14.2 before any
pass-through was looked at). Run with OMP_NUM_THREADS=1.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse, stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
N_PERM = 10_000
N_TRIAL = 1_000
LEADS, LAGS = (3, 2, 1), (0, 1, 2, 3)
WINDOWS = [(2004, 2009), (2009, 2014), (2014, 2019)]
HEAVY_PPP = ["A010301", "A010302", "A010901", "A010503", "A010501"]
DETECT = 0.2          # difference in pass-through across the interquartile range of exposure, set beforehand


def sums(g):
    """Sparse matrix that adds up rows by group."""
    return sparse.csr_matrix((np.ones(len(g)), (g, np.arange(len(g)))), shape=(g.max() + 1, len(g)))


def partial(M, groups, tol=1e-10, rounds=500):
    """Remove the means of each set of groups from the columns of M, in turn, until nothing changes."""
    M = np.array(M, dtype=float)
    if M.ndim == 1:
        M = M[:, None]
    if groups and not sparse.issparse(groups[0]):
        groups = [sums(g) for g in groups]
    sizes = [np.asarray(S.sum(axis=1)) for S in groups]
    for _ in range(rounds):
        shift = 0.0
        for S, n in zip(groups, sizes):
            m = (S @ M) / n
            M -= S.T @ m
            shift = max(shift, np.abs(m).max())
        if shift < tol or len(groups) == 1:
            break
    return M


def ols(y, X, cluster, n_effects):
    """Coefficients and country-clustered covariance for data whose effects are already removed."""
    if not sparse.issparse(cluster):
        cluster = sums(cluster)
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    u = y - X @ b
    G = cluster.shape[0]
    S = cluster @ (X * u[:, None])
    n, k = len(y), X.shape[1] + n_effects
    V = XtX @ (S.T @ S) @ XtX * G / (G - 1) * (n - 1) / (n - k)
    return b, V, G


def contrast(b, V, G, w):
    est = float(w @ b)
    se = float(np.sqrt(w @ V @ w))
    return {"b": est, "se": se, "p": float(2 * stats.t.sf(abs(est / se), G - 1))}


def prepare(d, threshold=0.005):
    """Add shocks at leads and lags, split by direction; months below the threshold count as no change."""
    d = d.sort_values(["country", "coicop", "month"]).copy()
    s = d.s.where(d.s.abs() >= threshold, 0.0)
    d["up"], d["down"] = s.clip(lower=0), s.clip(upper=0)
    d["t"] = d.month.dt.year * 12 + d.month.dt.month
    g = d.groupby(["country", "coicop"])
    for name in ("up", "down"):
        for k in LEADS:          # a gap in the months leaves the lead or lag missing
            d[f"{name}_lead{k}"] = g[name].shift(-k).where(g.t.shift(-k) - d.t == k)
        for k in LAGS:
            d[f"{name}_lag{k}"] = g[name].shift(k).where(d.t - g.t.shift(k) == k)
    d = d[d.month.between("2006-01", "2019-12")]
    return d


SHOCKS = [f"{n}_lead{k}" for n in ("up", "down") for k in LEADS] + [f"{n}_lag{k}" for n in ("up", "down") for k in LAGS]


def design(d, exposures, controls=()):
    """Columns: the shocks, then for each exposure its main effect and its product with the shock at lags 0 and 1."""
    cols, names = [d[c].to_numpy(float) for c in SHOCKS], list(SHOCKS)
    for e in list(exposures) + list(controls):
        x = d[e].to_numpy(float) / 100
        x = x - x.mean()
        cols.append(x); names.append(e)
        for n in ("up", "down"):
            for k in (0, 1):
                cols.append(x * d[f"{n}_lag{k}"].to_numpy(float)); names.append(f"{e}:{n}_lag{k}")
    return np.column_stack(cols), names


def run(d, exposures, controls=(), within_event=False):
    need = SHOCKS + list(exposures) + list(controls) + ["dlp"]
    d = d.dropna(subset=need)
    eff = [pd.factorize(d.country + d.coicop + d.month.dt.month.astype(str))[0], pd.factorize(d.coicop + d.month.astype(str))[0]]
    if within_event:
        eff.append(pd.factorize(d.country + d.month.astype(str))[0])
    X, names = design(d, exposures, controls)
    R = partial(np.column_stack([d.dlp.to_numpy(float), X]), eff)
    y, X = R[:, 0], R[:, 1:]
    keep = X.std(axis=0) > 1e-12            # columns absorbed by the effects drop out
    X, names = X[:, keep], [n for n, k in zip(names, keep) if k]
    cl = pd.factorize(d.country)[0]
    b, V, G = ols(y, X, cl, sum(g.max() + 1 for g in eff))
    return {"b": b, "V": V, "G": G, "names": names, "n": len(d), "d": d, "eff": eff, "cl": cl}


def pick(r, terms):
    w = np.zeros(len(r["names"]))
    for name, weight in terms.items():
        if name not in r["names"]:
            return {"b": np.nan, "se": np.nan, "p": np.nan}
        w[r["names"].index(name)] = weight
    return contrast(r["b"], r["V"], r["G"], w)


def passthrough(r, direction):
    return pick(r, {f"{direction}_lag0": 1, f"{direction}_lag1": 1})


def interaction(r, e, direction="up"):
    return pick(r, {f"{e}:{direction}_lag0": 1, f"{e}:{direction}_lag1": 1})


def shuffler(d, col):
    """Returns a function that gives each country another country's whole exposure history (by kind and year)."""
    ci, countries = pd.factorize(d.country, sort=True)
    ki, _ = pd.factorize(d.kind + d.year.astype(str), sort=True)
    table = np.full((len(countries), ki.max() + 1), np.nan)
    table[ci, ki] = d[col].to_numpy(float)

    def draw(rng):
        v = table[rng.permutation(len(countries))[ci], ki]
        return np.where(np.isnan(v), np.nanmean(v), v)      # a donor without that year: the mean
    return draw


def fast(D, y, eff, cl, e_values, X, n_fixed, n_eff):
    """D: a column of ones and the shocks at lags 0 and 1 (increases, then decreases). X holds the other
    regressors, effects removed, in its first n_fixed columns; the rest is filled here with the exposure
    and its products with the shocks. Returns the summed interaction for increases."""
    x = e_values / 100
    x = x - x.mean()
    X[:, n_fixed:] = partial(x[:, None] * D, eff)
    b, V, G = ols(y, X, cl, n_eff)
    w = np.zeros(X.shape[1]); w[n_fixed + 1] = 1; w[n_fixed + 2] = 1
    return contrast(b, V, G, w)


def randomise(r, e, rng, n=N_PERM):
    """Randomisation p for the interaction, and a trial with a planted effect of the size set beforehand."""
    d, cl = r["d"], sums(r["cl"])
    n_eff = sum(g.max() + 1 for g in r["eff"])
    eff = [sums(g) for g in r["eff"]]
    fixed = partial(np.column_stack([d.dlp.to_numpy(float)] + [d[c].to_numpy(float) for c in SHOCKS]), eff)
    y = np.ascontiguousarray(fixed[:, 0])
    k = fixed.shape[1] - 1
    X = np.empty((len(y), k + 5))
    X[:, :k] = fixed[:, 1:]
    D = np.column_stack([np.ones(len(d))] + [d[f"{n}_lag{k}"].to_numpy(float) for n in ("up", "down") for k in (0, 1)])
    up0 = d.up_lag0.to_numpy(float)
    obs = fast(D, y, eff, cl, d[e].to_numpy(float), X, k, n_eff)
    ok = d.dropna(subset=[e])
    iqr = np.subtract(*np.percentile(ok.drop_duplicates(["country", "kind", "year"])[e] / 100, [75, 25]))
    plant = DETECT / iqr
    draws = np.empty(n)
    draw = shuffler(d, e)
    alarms = hits = trials = 0
    for i in range(n):
        ev = draw(rng)
        res = fast(D, y, eff, cl, ev, X, k, n_eff)
        draws[i] = res["b"]
        if i < N_TRIAL:
            trials += 1
            alarms += res["p"] < .05
            x = ev / 100 - np.mean(ev / 100)
            extra = plant * x * up0          # the planted effect arrives in the month of the change
            y2 = y + partial(extra, eff)[:, 0]
            hits += fast(D, y2, eff, cl, ev, X, k, n_eff)["p"] < .05
    return {"b_check": obs["b"], "p_randomisation": float((np.abs(draws) >= abs(obs["b"])).mean()),
            "false_alarm_rate": alarms / trials, "detection_rate_planted": hits / trials,
            "planted_per_unit": plant, "interquartile_range": iqr}


def h7(rng):
    panel = pd.read_csv(ROOT / "data" / "processed" / "price_panel.csv")
    use = pd.read_csv(ROOT / "data" / "processed" / "online_use.csv").set_index(["country", "year"])
    p = panel[panel.group.isin(["heavy", "comparison"])].copy()
    p["gap"] = np.log(p.pli / 100).abs()
    g = p.groupby(["country", "year", "group"]).gap.mean().unstack()
    diff = (g.heavy - g.comparison)

    def at(col, c, y):
        for step in (0, -1, 1):
            v = use[col].get((c, y + step), np.nan)
            if not np.isnan(v):
                return v
        return np.nan

    rows = []
    for a, b in WINDOWS:
        for c in sorted(p.country.unique()):
            rows.append({"country": c, "window": f"{a}-{b}", "start": diff.get((c, a), np.nan),
                         "change": diff.get((c, b), np.nan) - diff.get((c, a), np.nan),
                         "dlook": (at("look", c, b) - at("look", c, a)) / 10, "dbuy": (at("buy_any", c, b) - at("buy_any", c, a)) / 10})
    w = pd.DataFrame(rows).dropna()
    out = []
    for label, xs in [("looking and buying", ["dlook", "dbuy"]), ("looking alone", ["dlook"]), ("buying alone", ["dbuy"]),
                      ("looking and buying, starting difference held fixed", ["dlook", "dbuy", "start"])]:
        eff = [pd.factorize(w.window)[0]]
        R = partial(np.column_stack([w.change] + [w[x] for x in xs]), eff)
        b, V, G = ols(R[:, 0], R[:, 1:], pd.factorize(w.country)[0], 3)
        for j, x in enumerate(xs):
            if x == "start":
                continue
            v = np.zeros(len(xs)); v[j] = 1
            out.append({"version": label, "term": {"dlook": "looking-up, per 10 points", "dbuy": "buying, per 10 points"}[x],
                        **contrast(b, V, G, v), "rows": len(w), "countries": w.country.nunique()})
    w.to_csv(ART / "h7_windows.csv", index=False, float_format="%.5g")
    return pd.DataFrame(out)


def main():
    rng = np.random.default_rng(2026)
    panel = pd.read_csv(ROOT / "data" / "processed" / "tax_panel.csv")
    panel["month"] = pd.PeriodIndex(panel.month, freq="M")
    d = prepare(panel)

    # --- pass-through by month around a change, no exposure (description and H5)
    base = run(d, [])
    rows = []
    for n in ("up", "down"):
        for k in LEADS:
            rows.append({"direction": n, "month": -k, **pick(base, {f"{n}_lead{k}": 1})})
        for k in LAGS:
            rows.append({"direction": n, "month": k, **pick(base, {f"{n}_lag{k}": 1})})
    pd.DataFrame(rows).sort_values(["direction", "month"]).to_csv(ART / "passthrough_by_month.csv", index=False, float_format="%.5g")
    up, down = passthrough(base, "up"), passthrough(base, "down")
    h5 = pick(base, {"up_lag0": 1, "up_lag1": 1, "down_lag0": -1, "down_lag1": -1})
    ev = d[(d.up_lag0 > 0) | (d.down_lag0 < 0)]
    levels = [{"quantity": "pass-through of increases, month of the change and the next", **up},
              {"quantity": "pass-through of decreases, month of the change and the next", **down},
              {"quantity": "H5 increases minus decreases", **h5},
              {"quantity": "pass-through of increases, three months before", **pick(base, {"up_lead3": 1, "up_lead2": 1, "up_lead1": 1})},
              {"quantity": "pass-through of decreases, three months before", **pick(base, {"down_lead3": 1, "down_lead2": 1, "down_lead1": 1})}]
    by_kind = []
    for kind, q in d.groupby("kind"):
        r = run(q, [])
        by_kind.append({"kind": kind, "increase": passthrough(r, "up")["b"], "increase_p": passthrough(r, "up")["p"],
                        "decrease": passthrough(r, "down")["b"], "class_months_up": int((q.up_lag0 > 0).sum()),
                        "class_months_down": int((q.down_lag0 < 0).sum())})
    pd.DataFrame(by_kind).to_csv(ART / "passthrough_by_kind.csv", index=False, float_format="%.5g")
    pd.DataFrame(levels).assign(rows=base["n"], countries=base["G"], class_months_up=int((ev.up_lag0 > 0).sum()),
                                class_months_down=int((ev.down_lag0 < 0).sum())).to_csv(ART / "passthrough_levels.csv", index=False, float_format="%.5g")

    # --- H4: buying that kind online
    checks = []
    def add(label, r, e, hyp):
        checks.append({"hypothesis": hyp, "check": label, **interaction(r, e), "decreases_b": interaction(r, e, "down")["b"],
                       "rows": r["n"], "countries": r["G"]})
    h4 = run(d, ["buy_kind"]); add("as designed", h4, "buy_kind", "H4")
    h4w = run(d, ["buy_kind"], within_event=True); add("bracket: inside one tax change (country by month effects)", h4w, "buy_kind", "H4")
    for t in (0.003, 0.01):
        add(f"changes of at least {t}", run(prepare(panel, t), ["buy_kind"]), "buy_kind", "H4")
    broad = d.assign(n_up=d.groupby(["country", "month"]).up.transform(lambda s: (s > 0).sum()))
    months_broad = broad[broad.n_up >= 5][["country", "month"]].drop_duplicates()
    key = set(zip(months_broad.country, months_broad.month))
    def only_broad(q):
        q = q.copy()
        for k in LEADS:
            m = q.month + k
            q[f"up_lead{k}"] = q[f"up_lead{k}"].where([(c, x) in key for c, x in zip(q.country, m)], 0.0)
        for k in LAGS:
            m = q.month - k
            q[f"up_lag{k}"] = q[f"up_lag{k}"].where([(c, x) in key for c, x in zip(q.country, m)], 0.0)
        return q
    add("broad increases only (five or more of the ten classes)", run(only_broad(d), ["buy_kind"]), "buy_kind", "H4")
    add("without food", run(d[d.kind != "I_BFOOD"], ["buy_kind"]), "buy_kind", "H4")
    loo = [interaction(run(d[d.country != c], ["buy_kind"]), "buy_kind")["b"] for c in sorted(d.country.unique())]
    checks.append({"hypothesis": "H4", "check": "leave one country out: lowest estimate", "b": min(loo)})
    checks.append({"hypothesis": "H4", "check": "leave one country out: highest estimate", "b": max(loo)})

    # --- H6: looking up goods online (country level); looking and buying cannot be told apart across countries
    h6 = run(d, ["look"]); add("looking alone (as designed)", h6, "look", "H6")
    add("buying anything online alone", run(d, ["buy_any"]), "buy_any", "H6")
    both = run(d, ["look", "buy_any"]); add("looking, with buying held fixed", both, "look", "H6")
    add("buying, with looking held fixed", both, "buy_any", "H6")
    add("looking, with growth of the economy held fixed", run(d, ["look"], controls=["growth"]), "look", "H6")
    add("looking, broad increases only", run(only_broad(d), ["look"]), "look", "H6")
    loo = [interaction(run(d[d.country != c], ["look"]), "look")["b"] for c in sorted(d.country.unique())]
    checks.append({"hypothesis": "H6", "check": "leave one country out: lowest estimate", "b": min(loo)})
    checks.append({"hypothesis": "H6", "check": "leave one country out: highest estimate", "b": max(loo)})
    pd.DataFrame(checks).to_csv(ART / "tax_interaction_checks.csv", index=False, float_format="%.5g")

    trial = []
    for hyp, r, e in [("H4", h4, "buy_kind"), ("H6", h6, "look")]:
        trial.append({"hypothesis": hyp, "exposure": e, **randomise(r, e, rng)})
    trial = pd.DataFrame(trial)
    trial.to_csv(ART / "tax_randomisation.csv", index=False, float_format="%.5g")

    # exposure and the tax changes themselves: does exposure go with the size or direction of changes
    evm = d[(d.up_lag0 > 0) | (d.down_lag0 < 0)].assign(size=lambda q: q.up_lag0 + q.down_lag0)
    one = evm.groupby(["country", "month"]).agg(size=("size", "median"), look=("look", "first"), buy_any=("buy_any", "first"),
                                                 growth=("growth", "first")).reset_index()
    pd.DataFrame([{"pair": f"{a} and {b}", "rank_correlation": stats.spearmanr(one[a], one[b], nan_policy="omit")[0], "tax_changes": len(one)}
                  for a, b in [("size", "look"), ("size", "growth"), ("look", "growth"), ("look", "buy_any")]]
                 ).to_csv(ART / "tax_changes_and_exposure.csv", index=False, float_format="%.3g")

    t7 = h7(rng)
    t7.to_csv(ART / "h7_tests.csv", index=False, float_format="%.5g")

    # --- the four new claims join the four earlier ones
    old = pd.read_csv(ART / "headline_tests.csv")[["claim", "expected", "b", "p", "b_other_end_of_bracket"]]
    i4, i4w, i6 = interaction(h4, "buy_kind"), interaction(h4w, "buy_kind"), interaction(h6, "look")
    q7 = t7[t7.term.str.startswith("looking")].set_index("version")
    new = pd.DataFrame([
        {"claim": "H4 tax increases pass into prices more where more people buy that kind of good online", "expected": "positive",
         "b": i4["b"], "p": i4["p"], "b_other_end_of_bracket": i4w["b"]},
        {"claim": "H5 tax increases pass into prices more than decreases", "expected": "positive", "b": h5["b"], "p": h5["p"],
         "b_other_end_of_bracket": np.nan},
        {"claim": "H6 tax increases pass into prices more where more people look up goods online", "expected": "positive",
         "b": i6["b"], "p": i6["p"], "b_other_end_of_bracket": np.nan},
        {"claim": "H7 price gaps of online-heavy goods close where looking-up rose, buying held fixed", "expected": "negative",
         "b": q7.loc["looking and buying", "b"], "p": q7.loc["looking and buying", "p"],
         "b_other_end_of_bracket": q7.loc["looking and buying, starting difference held fixed", "b"]}])
    allt = pd.concat([old, new], ignore_index=True)
    allt["p_adjusted"] = multipletests(allt.p, method="fdr_bh")[1]
    allt["p_any_dependence"] = multipletests(allt.p, method="fdr_by")[1]
    sign = np.where(allt.expected == "negative", -1, 1)
    allt["sign_as_expected_at_both_ends"] = (sign * allt.b > 0) & ((sign * allt.b_other_end_of_bracket > 0) | allt.b_other_end_of_bracket.isna())
    allt.to_csv(ART / "headline_tests_all.csv", index=False, float_format="%.5g")
    print(allt.to_string())
    print(pd.DataFrame(levels).to_string())
    print(trial.to_string())


if __name__ == "__main__":
    main()
