"""What could step 26 have seen, and do Russian companies name fewer countries whoever the hackers are? The second part was added after step 26 was read.

Power: keep the real report x group x company table, draw `named` from the fitted company and group effects with a chosen own-bloc effect, and repeat
step 26's shuffle test (500 shuffles). Also counts each bloc's reports on its own groups by period (volume only: silence is not evidence of reluctance).
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

spec = importlib.util.spec_from_file_location("naming", Path(__file__).with_name("26_vendor_naming.py"))
naming = importlib.util.module_from_spec(spec)
spec.loader.exec_module(naming)
ART = naming.ART


def main():
    rng = np.random.default_rng(2026)
    d = naming.load()
    s = d[(d.group_country != "") & (d.about == "main") & (d.commercial == 1)].reset_index(drop=True)
    rows = []
    naming.N_PERM = 500
    for effect in (0, -1.5, -3):
        hit = []
        for _ in range(200):
            g, c = s.group.map({k: rng.normal(0, 1) for k in sorted(set(s.group))}), s.company.map({k: rng.normal(0, .8) for k in sorted(set(s.company))})
            y = pd.Series((rng.random(len(s)) < expit(-.5 + g + c + effect * s.friendly)).astype(float))
            hit.append(naming.permute(s, y, rng) < .05)
        rows.append(dict(what="power", case=f"own-bloc effect {effect} log-odds", value=np.mean(hit)))
    naming.N_PERM = 10_000
    # Russian companies against all others, on groups that are not Russian
    t = s[s.gbloc != "RU"].copy()
    obs_rows = t[(t.vbloc == "RU")]
    t["friendly"] = (t.vbloc == "RU").astype(float)
    diff, n1 = naming.within(t, t.named)
    comp = sorted(set(t.company))
    home = dict(zip(t.company, t.vbloc))
    b, idx = np.array([home[c] for c in comp]), t.company.map({c: i for i, c in enumerate(comp)}).to_numpy()
    null = []
    for _ in range(10_000):
        t["friendly"] = (rng.permutation(b)[idx] == "RU").astype(float)
        null.append(naming.within(t, t.named)[0])
    null = np.array([x for x in null if not np.isnan(x)])
    rows += [dict(what="Russian companies on non-Russian groups", case=k, value=v) for k, v in
             (("reports", len(obs_rows)), ("compared within group", n1), ("share naming", obs_rows.named.mean()), ("within-group difference", diff), ("p, shuffling companies", (1 + (np.abs(null) >= abs(diff) - 1e-12).sum()) / (1 + len(null))))]
    d["period"] = np.where(d.year_out < 2017, "2014-2016", "2017-2023")
    v = d[(d.commercial == 1) & (d.group_country != "") & (d.about == "main")]
    for b in ("West", "RU", "CN"):
        for p, w in v[v.vbloc == b].groupby("period"):
            rows.append(dict(what=f"{b} companies' reports on own bloc", case=p, value=f"{int(w.friendly.sum())} of {len(w)}"))
    out = pd.DataFrame(rows)
    out.to_csv(ART / "vendor_power.csv", index=False)
    print(out.to_string())
    print(s[s.friendly == 1][["date", "company", "group", "origin", "country", "indicators", "year"]].to_string())


if __name__ == "__main__":
    main()
