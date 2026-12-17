"""Drafting step 27: did the recruiters' stop-list of January 2026 cut recruiting in the countries on it? (design C in conflict-zdj.5.18)

Earlier: the country map of Ukraine's "I Want to Live" project in the Internet Archive's copy of 17 July 2026 (the size of each dot gives the range). The page says
22 January 2026, but it still says so now that its contents are newer, so the table dates from anywhere between those days: after the list began, not before.
Later: the same project's table as read in December 2026 (step 19; contents of about October). Both reserve all rights, so neither is in git. Run with --record to list the fetched table.
Later counts also add men who signed before 2026 and were identified late, in listed and unlisted countries alike.
"""
from __future__ import annotations

import hashlib
import html
import io
import re
import sys
import urllib.request
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, ART = ROOT / "data" / "raw", ROOT / "artifacts"
F = RAW / "handcoded_foreigners"
PAGE = "https://web.archive.org/web/20260717121748id_/https://stoprussianrecruiters.org/russia-foreign-recruitment-countries"
DOT = {"2.5": 1, "4.5": 2, "7": 3, "10": 4}
BAND = {"1-99": 1, "100-499": 2, "500-999": 3, "1000+": 4}
lists = import_module("19_fetch_foreign_lists")
N_PERM = 10_000


def earlier() -> pd.DataFrame:
    path, name = F / "country_bands_earlier.csv", "handcoded_foreigners/country_bands_earlier.csv"
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(urllib.request.Request(PAGE, headers={"User-Agent": "research-script"}), timeout=180) as r:
            page = r.read().decode("utf-8")
        dots = re.findall(r'<circle r="([\d.]+)"[^>]*aria-label="([^"]+)"', page)
        data = pd.DataFrame(sorted((html.unescape(c), DOT[r]) for r, c in dots), columns=["country", "range"]).to_csv(index=False).encode()
    sums = pd.read_csv(RAW / "checksums.csv")
    got = hashlib.sha256(data).hexdigest()
    if "--record" in sys.argv and name not in set(sums.file):
        sums = pd.concat([sums, pd.DataFrame([{"file": name, "sha256": got}])]).sort_values("file")
        sums.to_csv(RAW / "checksums.csv", index=False)
    if got != sums.set_index("file").sha256.get(name):
        raise SystemExit(f"{name}: not the table this analysis used")
    path.write_bytes(data)
    return pd.read_csv(io.BytesIO(data))


def shuffle(d: pd.DataFrame, y: str, strata: list[str]) -> tuple[float, float, float]:
    """Difference in the share with y between listed and unlisted countries; labels shuffled inside strata."""
    groups = [g.index.to_numpy() for _, g in d.groupby(strata)]
    v, lab, rng = d[y].to_numpy(float), d.listed.to_numpy(bool), np.random.default_rng(2026)
    expect = sum(lab[g].sum() * v[g].mean() for g in groups)
    seen = v[lab].sum() - expect
    draws = np.empty(N_PERM)
    for i in range(N_PERM):
        draws[i] = sum(v[rng.permutation(g)[: lab[g].sum()]].sum() for g in groups) - expect
    return seen, (1 + (np.abs(draws) >= abs(seen) - 1e-9).sum()) / (N_PERM + 1), expect


def main() -> None:
    j, b = earlier(), pd.read_csv(F / "country_bands.csv")
    odd = sorted(set(j.country) - set(lists.ISO))
    print(len(j), "countries in the earlier table; names not in the table of codes:", odd)
    if odd:
        raise SystemExit("add these names to ISO in step 19")
    j["iso3"] = j.country.map(lists.ISO)
    d = b.dropna(subset=["iso3"]).merge(j.dropna(subset=["iso3"])[["iso3", "range"]], on="iso3", how="outer")
    d["before"], d["after"] = d.range.fillna(0).astype(int), d.recruits.map(BAND).fillna(0).astype(int)
    stop = pd.read_csv(F / "stop_list.csv")
    listed = set(stop[stop.list.str.contains("confirmed by")].iso3)
    d["unconfirmed"] = d.iso3.isin(set(stop.iso3) - listed)
    d["listed"] = d.iso3.isin(listed)
    d["up"] = d.after.gt(d.before).astype(int)
    print("listed countries in neither table:", sorted(listed - set(d.iso3)))
    d["soviet"] = d.iso3.isin("ARM AZE BLR EST GEO KAZ KGZ LTU LVA MDA TJK TKM UZB".split())
    t = d.groupby(["listed", "before"]).agg(countries=("up", "size"), moved_up=("up", "sum")).reset_index()
    t.to_csv(ART / "stop_list_moves.csv", index=False)
    print(t.to_string(index=False))
    d["continent"] = d.continent.fillna("none")
    rows = []
    known = d[d.before.between(1, 3)]  # on the earlier table, and with a higher range to move to
    for label, part, strata in [
        ("all countries on the earlier table, within its range", known, ["before"]),
        ("the same, within range and continent", known, ["before", "continent"]),
        ("the same, without former Soviet states", known[~known.soviet], ["before", "continent"]),
        # added after the results: recruiting there had mostly ended, or Russia had promised to stop, before the list existed
        ("the same, without India, Nepal, Sri Lanka and Cuba", known[~known.iso3.isin(["IND", "NPL", "LKA", "CUB"])], ["before", "continent"]),
        ("the same, unconfirmed listings left out", known[~known.unconfirmed], ["before", "continent"]),
    ]:
        part = part.reset_index(drop=True)
        extra, p, expect = shuffle(part, "up", strata)
        rows.append((label, len(part), int(part.listed.sum()), int(part.up[part.listed].sum()), round(expect, 2), int(part.up[~part.listed].sum()), p))
    r = pd.DataFrame(rows, columns=["test", "countries", "listed", "listed_moved_up", "expected_if_list_made_no_difference", "unlisted_moved_up", "p"])
    r.round(4).to_csv(ART / "stop_list_tests.csv", index=False)
    print(r.round(3).to_string(index=False))
    # power: if the list had stopped recruiting outright, listed countries would have moved up never
    k = known.reset_index(drop=True).copy()
    k.loc[k.listed, "up"] = 0
    print("p if no listed country had moved up:", round(shuffle(k, "up", ["before"])[1], 4))
    print(d[d.up.eq(1) & d.before.gt(0)][["country", "before", "after", "listed"]].to_string(index=False))


if __name__ == "__main__":
    main()
