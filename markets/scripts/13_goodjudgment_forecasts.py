"""Markets step 13: Good Judgment Project questions, with the market price and the poll at fixed times.

The same questions were put to prediction markets (play stakes) and to polls (people giving
probabilities, alone or in teams). This step reads both at the four times step 05 uses for
Polymarket and Kalshi: a week after a question opened, and 30, 7 and 1 days before it closed.

Questions kept: closed, two options, not conditional on another event. `KIND` below is a hand coding
of those about armed conflict or a leader leaving office, made on 2026-12-15 from the question
wording, with the outcomes visible in the same file. The names of kinds follow step 03, plus 'clash or onset of
fighting' and 'talks'. Everything else is 'other'.

Market price: the last trade price before the moment in each market that had traded the question
and had not yet stopped for good, averaged over those markets. Prices in the files always refer to
option (a), 'yes', whichever side was traded.
Poll: each person's latest probability for 'yes', if given in the 30 days before the moment and not withdrawn,
averaged; at least ten people. Superforecasters (conditions 5*) are kept apart, as is their market.

Writes data/processed/gjp_forecasts.csv (one row per question).
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data" / "raw" / "goodjudgment", ROOT / "data" / "processed"
POINTS = {"a week after opening": ("open", 7), "30 days before close": ("close", 30), "7 days before close": ("close", 7), "1 day before close": ("close", 1)}
WINDOW, MIN_PEOPLE = pd.Timedelta(days=30), 10

KIND = {
    "strike or attack": [1121, 1153, 1352, 1443, 1494, 1535],
    "clash or onset of fighting": [1065, 1096, 1212, 1220, 1246, 1248, 1324, 1349, 1391, 1415, 1430, 1461, 1487, 1502, 1505, 1520, 1541, 5003],
    "invasion or ground operation": [1047, 1054, 1098, 1142, 1160, 1180, 1392, 1429, 1457],
    "truce or peace deal": [1150, 1279, 1294, 1332, 1368, 1397],
    "talks": [1020, 1063, 1081, 1100, 1353, 1529],
    "territory": [1074, 1104, 1139, 1179, 1207, 1358, 1394, 1427],
    "nuclear or missile test": [1055, 1089, 1416],
    "waterway": [1128],
    "leader exit or coup": [1012, 1017, 1026, 1036, 1038, 1039, 1040, 1041, 1043, 1049, 1051, 1060, 1064, 1067, 1086, 1106, 1114, 1117, 1131, 1177, 1178,
                            1182, 1199, 1386, 1428, 1440, 1459, 1474, 1513, 1524, 1533, 1543, 6379],
}
# asked as 'will X remain in office': turned round so that 1 always means the leader left
TURNED = [1026, 1038, 1039, 1040]
LUMENOGIC = ["lum1.yr2", "lum2.yr2", "lum1.yr3", "lum2a.yr3", "lum2.yr3"]
INKLING = ["inkling.yr3", "control.yr4", "batch.notrain.yr4", "batch.train.yr4", "teams.yr4", "supers.yr4"]


def plain(text: str) -> str:
    """Question wording without markup, for matching one season's market names to questions."""
    return re.sub(r"[^a-z0-9]", "", re.sub(r"<.*?>", "", str(text).lower()))


def questions() -> pd.DataFrame:
    text = (RAW / "ifps.csv").read_bytes().decode("latin-1").replace("\r\n", "\n").replace("\r", "\n")
    q = pd.read_csv(io.StringIO(text))
    q = q[(q["q_status"] == "closed") & (q["q_type"] == 0) & (q["n_opts"] == 2)].copy()
    yes_first = q["options"].str.contains(r"\(a\)\s*Yes", case=False, regex=True)
    print(f"{len(q)} closed two-option unconditional questions; dropped because option (a) is not 'yes': {q.loc[~yes_first, 'ifp_id'].tolist()}")
    q = q[yes_first].copy()
    q["number"] = q["ifp_id"].str[:4].astype(int)
    q["opened"] = pd.to_datetime(q["date_start"], format="%m/%d/%y")
    q["closed"] = pd.to_datetime(q["date_closed"].str.split().str[0], format="%m/%d/%y")
    q["resolved_yes"] = q["outcome"].map({"a": 1.0, "b": 0.0})
    kind = {n: k for k, numbers in KIND.items() for n in numbers}
    missing = sorted(set(kind) - set(q["number"]))
    if missing:
        raise SystemExit(f"coded questions not in the sample: {missing}")
    q["kind"] = q["number"].map(kind).fillna("other")
    return q


def trades(q: pd.DataFrame) -> pd.DataFrame:
    """Every trade as market, question number, time, price of 'yes' (0 to 1)."""
    out = []
    for name in LUMENOGIC:
        d = pd.read_csv(RAW / f"pm_transactions.{name}.csv", low_memory=False)
        d.columns = [c.lower() for c in d.columns]
        d = d[d["op.type"].str.lower() == "trade"]
        d = d[d["outcome"] == "a"]
        price = d["trade.price"] if "trade.price" in d else d["price"]
        when = pd.to_datetime(d["timestamp"].str[:19], format="%Y-%m-%d %H:%M:%S")
        out.append(pd.DataFrame({"market": name, "number": d["ifpid"], "time": when, "price": price / 100}))
    by_text = {plain(t): n for t, n in zip(q["q_text"], q["number"])}
    for name in INKLING:
        d = pd.read_csv(RAW / f"pm_transactions.{name}.csv", encoding="latin-1", low_memory=False)
        d.columns = [c.lower().replace("_", ".") for c in d.columns]
        d = d[d["stock.name"] == "Yes"]
        if name == "inkling.yr3":
            number = d["market.name"].map(lambda s: by_text.get(plain(s)))
        else:
            number = pd.to_numeric(d["market.name"].str.extract(r"^(\d{4})")[0])
        out.append(pd.DataFrame({"market": name, "number": number, "time": pd.to_datetime(d["created.at"], format="%m/%d/%y %H:%M"),
                                 "price": d["price.after"].str.rstrip("%").astype(float) / 100}))
    t = pd.concat(out).dropna(subset=["number", "price", "time"])
    t = t[t["number"].isin(q["number"])]
    return t.sort_values(["market", "number", "time"], kind="stable")


def polls(q: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for year in (1, 2, 3, 4):
        d = pd.read_csv(RAW / f"survey_fcasts.yr{year}.csv", low_memory=False,
                        usecols=["ifp_id", "ctt", "user_id", "fcast_type", "answer_option", "value", "timestamp"], dtype={"user_id": str})
        d = d[(d["answer_option"] == "a") & d["ifp_id"].isin(q["ifp_id"])]
        d["time"] = pd.to_datetime(d["timestamp"])
        parts.append(d)
    d = pd.concat(parts)
    d["number"] = d["ifp_id"].str[:4].astype(int)
    d["super"] = d["ctt"].str.startswith("5")
    return d.sort_values(["number", "time"], kind="stable")


def poll_at(d: pd.DataFrame, at: pd.Timestamp) -> tuple[float, int]:
    d = d[d["time"] <= at].drop_duplicates("user_id", keep="last")
    d = d[(d["time"] >= at - WINDOW) & (d["fcast_type"] != 4)]
    return (d["value"].mean(), len(d)) if len(d) >= MIN_PEOPLE else (np.nan, len(d))


def market_at(t: pd.DataFrame, at: pd.Timestamp, last: pd.Series) -> tuple[float, int]:
    t = t[(t["time"] <= at) & (t["market"].map(last) >= at)]
    prices = t.groupby("market")["price"].last()
    return (prices.mean(), len(prices)) if len(prices) else (np.nan, 0)


def main() -> None:
    q = questions()
    t, d = trades(q), polls(q)
    last = t.groupby("market")["time"].max()
    by_trade, by_poll = dict(tuple(t.groupby("number"))), dict(tuple(d.groupby("number")))
    rows = []
    for r in q.itertuples():
        turn = r.number in TURNED
        flip = (lambda p: 1 - p) if turn else (lambda p: p)
        tr, po = by_trade.get(r.number, t.iloc[:0]), by_poll.get(r.number, d.iloc[:0])
        row = {"ifp_id": r.ifp_id, "question": r.q_text, "kind": r.kind, "opened": r.opened.date(), "closed": r.closed.date(),
               "resolved_yes": flip(r.resolved_yes), "turned_round": turn}
        for name, (anchor, days) in POINTS.items():
            at = r.opened + pd.Timedelta(days=days) if anchor == "open" else r.closed - pd.Timedelta(days=days)
            if not (r.opened <= at <= r.closed - pd.Timedelta(days=1)):
                at = pd.NaT
            for group, trade_part, poll_part in (("ordinary", tr[tr["market"] != "supers.yr4"], po[~po["super"]]), ("super", tr[tr["market"] == "supers.yr4"], po[po["super"]])):
                m, n_markets = market_at(trade_part, at, last) if pd.notna(at) else (np.nan, 0)
                p, n_people = poll_at(poll_part, at) if pd.notna(at) else (np.nan, 0)
                row |= {f"market, {group}, {name}": flip(m), f"poll, {group}, {name}": flip(p)}
                if group == "ordinary":
                    row |= {f"markets, {name}": n_markets, f"people, {name}": n_people}
        rows.append(row)
    f = pd.DataFrame(rows).round(6)
    f.to_csv(PROC / "gjp_forecasts.csv", index=False)
    f["group"] = np.where(f["kind"] == "other", "other", np.where(f["kind"] == "leader exit or coup", "leader exit", "conflict"))
    print(f"{len(f)} questions; {len(t):,} trades; {len(d):,} poll forecasts")
    print(f.groupby("kind")["resolved_yes"].agg(["size", "sum"]))
    cols = [c for c in f.columns if c.startswith(("market,", "poll,"))]
    print(f.groupby("group")[cols].count().T)


if __name__ == "__main__":
    main()
