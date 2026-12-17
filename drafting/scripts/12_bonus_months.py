"""Drafting step 12: regional payment for signing a military contract, 83 regions by month, February 2022 to November 2026.

Three sources, joined by one rule each:
  to June 2024   Novaya Gazeta Europe's monthly table for the 51 regions that raised their payment; the others paid nothing or one flat sum,
                 read from the first archived copy of the gogov.ru table (April 2024). When a flat sum began is not known: `start_unknown`.
  from July 2024 dated changes coded by hand from the Conflict Intelligence Team's briefs, plus changes only the gogov.ru table shows.
The gogov.ru table lags. A change in it counts only if no brief reported that sum in the year before or the two weeks after, and if it does not
fall within 60 days after a brief that gives another sum. It is dated to the middle of the interval between the two copies, except those
first seen in September 2024: the table has no copy between April and then, and most regions raised their payment on 1 August, when the
president asked for at least 400,000. Cuts the briefs call unannounced take their date from the table. Where a brief's "up from" sum is not
the sum in force so far, a step was missed: it goes in halfway between the last known step and that brief.
Sums are for a Russian civilian who signs an ordinary one-year contract. City, district and company money is left out where the source allows.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, ART = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "artifacts"
SLUG = dict(x.split("=") for x in """adg=AD alt=AL altkr=ALT amr=AMU arkh=ARK ast=AST bash=BA blg=BEL brn=BRY brt=BU vld=VLA vlg=VGG vlgd=VLG vrzh=VOR
dg=DA eao=YEV zbk=ZAB ivnv=IVA ing=IN irk=IRK kbr=KB klg=KGD klm=KL klga=KLU kmch=KAM krch=KC krl=KR kmr=KEM krv=KIR kmi=KO ktm=KOS krd=KDA kry=KYA
krg=KGN krsk=KRS lo=LEN lpts=LIP mgd=MAG mrl=ME mrd=MO msk=MOW mo=MOS mrm=MUR nao=NEN ngo=NIZ nvg=NGR nso=NVS omsk=OMS orb=ORE orl=ORL pnz=PNZ prm=PER
prim=PRI psk=PSK rst=ROS rzn=RYA smr=SAM spb=SPE srt=SAR yak=SA skhl=SAK svo=SVE ost=SE sml=SMO srp=STA tmb=TAM rt=TA tvr=TVE tms=TOM tla=TUL tva=TY tmn=TYU
udm=UD uln=ULY khbr=KHA khks=KK hmao=KHM chlb=CHE che=CE chvsh=CU chuk=CHU yam=YAN yar=YAR""".split())
SWITCH = pd.Timestamp("2024-07-01")
FEDERAL = [("2022-02-01", 0), ("2022-09-21", 195_000), ("2024-08-01", 400_000)]  # decree of November 2022, backdated to September; July 2024


TOTALS = {("BA", 905_000)}  # the table's figure holds the federal 400,000: the sum was 505,000 before and after
UNSURE = "conflicts|does not match|enterprises|named units|unannounced|derived|source says"  # notes on old sums not to be relied on


def same(a: float, b: float) -> bool:
    return abs(a - b) <= 0.03 * max(a, b)


def sources():
    g = pd.read_csv(RAW / "russia_bonuses" / "gogov.csv", dtype=str)
    g = g[g.slug.isin(SLUG)]
    g["code"], g["copied"] = g.slug.map(SLUG), pd.to_datetime(g.copied.str[:8])
    table = g.assign(v=pd.to_numeric(g.regional)).pivot_table(index="copied", columns="code", values="v", dropna=False).fillna(0)
    assert table.shape[1] == 83
    names = pd.read_csv(RAW / "handcoded_russia" / "regions.csv")
    n = pd.read_csv(RAW / "russia_bonuses" / "novaya_gazeta_europe.tsv", sep="\t", index_col=0, dtype=str)
    n = n.map(lambda s: np.nan if not isinstance(s, str) or not s.strip() else max(float(x.replace(",", "")) for x in re.findall(r"[\d,]+(?:\.\d+)?", s)))
    other = {"ХМАО (Югра)": "KHM", "Ямало-Ненецкий АО": "YAN", "Чукотский АО": "CHU", "Ненецкий АО": "NEN", "Кабардино-Балкарская республика": "KB",
             "Карачаево-Черкесская Республика": "KC"}
    n.index = [other.get(x.strip()) or dict(zip(names.mediazona_name, names.code))[x.strip()] for x in n.index]
    assert len(set(n.index)) == 51
    n.columns = pd.to_datetime(n.columns + "-01")
    c = pd.read_csv(RAW / "handcoded_bonuses" / "changes.csv")
    c = c[c.recruit == "standard"].assign(t=lambda d: pd.to_datetime(d.in_force_from.fillna(d.reported)))
    return table, n.ffill(axis=1).fillna(0), c.sort_values(["code", "t"]), names


def only_in_table(code: str, col: pd.Series, briefs: pd.DataFrame) -> list:
    out, prev_day, prev = [], col.index[0], col.iloc[0]
    for day, v in col.iloc[1:].items():
        if not same(v, prev) and v > 0:
            near = briefs[(briefs.t > day - pd.Timedelta(days=365)) & (briefs.t <= day + pd.Timedelta(days=14))]
            known = any(same(v, x) for x in near.new_rubles)
            recent = ((briefs.t > day - pd.Timedelta(days=60)) & (briefs.t <= day)).any()
            if not known and not recent and (code, v) not in TOTALS:
                out.append((pd.Timestamp("2024-08-01") if prev_day < SWITCH else (prev_day + (day - prev_day) / 2).normalize(), v, "table"))
        if v > 0:
            prev = v
        prev_day = day
    return out


def redate_quiet_cuts(col: pd.Series, b: pd.DataFrame) -> pd.DataFrame:
    b = b.copy()
    for i in b.index[b.note.fillna("").str.contains("unannounced")]:
        before = b.t[b.t < b.t[i]].max()
        seen = [d for d, v in col[(col.index > before + pd.Timedelta(days=60)) & (col.index < b.t[i])].items() if same(v, b.new_rubles[i])]
        if seen:
            last = col.index[col.index < seen[0]][-1]
            b.loc[i, "t"] = (last + (seen[0] - last) / 2).normalize()
    return b.sort_values("t")


def missed_steps(steps: list, b: pd.DataFrame) -> list:
    out = []
    for t, old, note in zip(b.t, b.old_rubles, b.note.fillna("")):
        before = [x for x in steps if x[0] < t]
        if t >= SWITCH and pd.notna(old) and not re.search(UNSURE, note) and not same(before[-1][1], old):
            out.append(((before[-1][0] + (t - before[-1][0]) / 2).normalize(), old, "inferred"))
    return out


def main() -> None:
    table, nge, briefs, names = sources()
    days = pd.date_range("2022-02-01", "2026-11-30")
    rows, added = [], []
    for code in names.code:
        b = redate_quiet_cuts(table[code], briefs[briefs.code == code])
        steps = [(m, v, "nge") for m, v in nge.loc[code].items()] if code in nge.index else [(days[0], table[code].iloc[0], "flat")]
        late = [(t, v, "brief") for t, v in zip(b.t, b.new_rubles) if t >= SWITCH]
        if code not in nge.index:
            late += [(t, v, "brief") for t, v in zip(b.t, b.new_rubles) if t < SWITCH and t > table.index[0]]
        extra = only_in_table(code, table[code], b)
        extra += missed_steps(sorted(steps + late + extra, key=lambda x: x[0]), b)
        added += [(code, t.date(), int(v), k) for t, v, k in extra]
        s = pd.DataFrame(steps + late + extra, columns=["t", "v", "basis"]).sort_values("t", kind="stable").drop_duplicates("t", keep="last").set_index("t")
        s = s.reindex(days.union(s.index)).ffill().reindex(days)
        m = s.groupby(s.index.to_period("M")).agg(regional_rubles=("v", "mean"), basis=("basis", "last"))
        m["code"], m["start_unknown"] = code, (code not in nge.index) & (m.index < pd.Period("2024-04")) & (table[code].iloc[0] > 0)
        rows.append(m.rename_axis("month").reset_index())
    fed = pd.Series({pd.Timestamp(t): v for t, v in FEDERAL}, dtype=float).reindex(days).ffill()
    d = pd.concat(rows)
    d["federal_rubles"] = d.month.map(fed.groupby(fed.index.to_period("M")).mean())
    d = d[["code", "month", "regional_rubles", "federal_rubles", "basis", "start_unknown"]]
    d[["regional_rubles", "federal_rubles"]] = d[["regional_rubles", "federal_rubles"]].round(0)
    assert len(d) == 83 * 58 and d.regional_rubles.notna().all()
    d.to_csv(OUT / "russia_bonus_months.csv", index=False)
    a = pd.DataFrame(added, columns=["code", "dated", "rubles", "basis"])
    a.to_csv(OUT / "russia_bonus_filled.csv", index=False)
    x = d.groupby("month").regional_rubles.agg(["mean", "median", "min", "max"]).round(-3)
    x["paying"] = d[d.regional_rubles > 0].groupby("month").size()
    x["paying"] = x.paying.fillna(0).astype(int)
    x.to_csv(ART / "russia_bonus_by_month.csv")
    print(x.iloc[::3].to_string())
    print("steps not dated by a brief:", a.basis.value_counts().to_dict())
    check(d, table)


def check(d: pd.DataFrame, table: pd.DataFrame) -> None:
    """Regional means against figures others published, and August 2023 against a separate survey of the regions."""
    published = [("2023-08", 186_000, "Re:Russia, 52 regions with a payment"), ("2023-12", 168_000, "iStories"), ("2024-03", 225_000, "iStories"),
                 ("2024-08", 596_000, "iStories, 19 August"), ("2024-12", 897_000, "iStories"), ("2025-12", 1_280_000, "Kluge, start of 2026"),
                 ("2026-04", 1_675_000, "Agentstvo"), ("2026-08", 1_650_000, "Kluge"), ("2026-11", 1_680_000, "Kluge, 1 December")]
    r = []
    for month, them, who in published:
        x = d[d.month.astype(str) == month].regional_rubles
        r.append((month, who, them, round(x[x > 0].mean() if "with a payment" in who else x.mean(), -3)))
    r = pd.DataFrame(r, columns=["month", "source", "published", "ours"])
    r["ratio"] = (r.ours / r.published).round(2)
    r.to_csv(ART / "russia_bonus_check.csv", index=False)
    print(r.to_string(index=False))
    survey = RAW / "handcoded_bonuses" / "nemoskva_august_2023.csv"
    if survey.exists():  # git-ignored: the publisher states no licence
        q = pd.read_csv(survey).set_index("code")[["volunteers", "contract"]].max(axis=1)
        x = d[d.month.astype(str) == "2023-08"].set_index("code").regional_rubles.reindex(q.index)
        print(f"August 2023 against NeMoskva's survey: rank correlation {q.corr(x, method='spearman'):.2f}, {len(q)} regions")


if __name__ == "__main__":
    main()
