"""Cut each report down to the sentences that could attribute the focal group, with publishers' names masked, for blind coding.

Also measures from the full text, without reading: how many indicators of compromise it gives. Writes to data/raw/vendor_reports/coding/
(git-ignored: the sentences belong to the publishers).
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "vendor_reports"
OUT = RAW / "coding"
PLACES = (r"china|chinese|prc|beijing|shanghai|russia\w*|moscow|kremlin|fsb|gru|svr|iran\w*|tehran|irgc|persian|farsi|north korea\w*|dprk|pyongyang|south korea\w*|korean|"
          r"united states|u\.s\.|american?|nsa|cia|five eyes|brit\w+|gchq|english-speaking|western|israel\w*|unit 8200|hebrew|fran\w+|french|dgse|spa(?:in|nish)|ital\w+|german\w*|"
          r"india|indian|indians|hindi|pakistan\w*|urdu|lahore|vietnam\w*|hanoi|turk\w+|palestin\w*|gaza|hamas|arabic|leban\w+|hezbollah|beirut|syria\w*|emirat\w+|uae|saudi|belarus\w*|minsk|"
          r"ukrain\w*|romanian?|japan\w*|taiwan\w*|colombia\w*|nigeria\w*|kazakh\w*|ethiopia\w*|mandarin|cyrillic|"
          r"中国|俄罗斯|俄|伊朗|朝鲜|北朝鲜|韩国|美国|印度|巴基斯坦|越南|以色列|台湾|土耳其|法国|중국|북한|러시아|미국|이란|한국|Росси\w+|Кита\w+|Украин\w+|США|Иран\w*|russ[oia]+|cines[ei]|iranian[oi]|nord ?corean[oi]")
CUES = (r"attribut|sponsor|state|government|nation|nexus|based (?:in|out)|originat|origin|behind|operat(?:e|ing|or|ed) (?:from|out|in)|linked|links? to|ties|affiliat|believ|assess|suspect|"
        r"speak|language|time ?zone|utc|gmt|working hours|locali[sz]|intelligence|military|ministry|army|interests?|aligned|actor|group|apt|hacker|contractor|indict|"
        r"背景|组织|来自|攻击者|政府|疑似|조직|배후|정부|해킹|групп|хакер|спецслужб|gruppo|matrice|governativ")
STRONG = r"attribut|sponsor|based|nexus|government|speaking|actors?\b|hackers?|group|apt|threat|state|origin|behind|linked|believed|operat|intelligence|army|military|language|aligned"
MASK_EXTRA = ("Unit42 GReAT Securelist Talos Threatpost X-Force iSIGHT WeLiveSecurity Falcon Insikt CTU ASEC SentinelLabs SentinelOne PwC PricewaterhouseCoopers "
              "Dell Mandiant FireEye Norton Broadcom Qihoo QiAnXin RedDrip Trellix Helios AutoFocus WildFire TrendLabs PaloAlto Paloaltonetworks Kaspersky ESET Symantec").split()
MULTI = ["Unit 42", "Counter Threat Unit", "Palo Alto Networks", "Palo Alto", "Trend Micro", "Check Point", "Recorded Future", "Positive Technologies", "Group-IB", "BAE Systems", "Citizen Lab", "360 Threat Intelligence", "Qihoo 360", "奇安信", "腾讯", "绿盟", "安恒", "안랩", "이스트시큐리티", "Касперск\\w*"]
IOC = re.compile(r"\b[a-f0-9]{64}\b|\b[a-f0-9]{40}\b|\b[a-f0-9]{32}\b|\b\d{1,3}(?:\[\.\]|\.)\d{1,3}(?:\[\.\]|\.)\d{1,3}(?:\[\.\]|\.)\d{1,3}\b|\b[\w-]+(?:\[\.\]|\[dot\])[\w.\[\]-]+", re.I)


def main():
    d = pd.read_csv(RAW / "report_list.csv", keep_default_na=False)
    d = d[d.status == "text"]
    d = d[d.groupby("group").publisher.transform("nunique") >= 2].copy()
    names = sorted({p for p in d.publisher if len(p) > 3 and p not in ("Blog", "Medium", "Rack")} | set(MULTI) | set(MASK_EXTRA), key=len, reverse=True)
    mask = re.compile(r"(?<![^\W_])(?:" + "|".join(n if "\\" in n else re.escape(n) for n in names) + r")(?![^\W_])", re.I)
    strong = re.compile(rf"(?:(?<![a-z])(?:{PLACES})(?![a-z]).{{0,70}}(?:{STRONG}))|(?:(?:{STRONG}).{{0,70}}(?<![a-z])(?:{PLACES})(?![a-z]))", re.I)
    alias = {}
    for o in json.loads((ROOT / "extension/data/attack_enterprise.json").read_text())["objects"]:
        if o["type"] == "intrusion-set" and not o.get("revoked"):
            alias[o["name"]] = o.get("aliases", [])
    place, cue = re.compile(rf"(?<![a-z])(?:{PLACES})(?![a-z])", re.I), re.compile(CUES, re.I)
    rng = np.random.default_rng(2026)
    ids = rng.permutation(len(d))
    items, auto = [], []
    for k, r in zip(ids, d.itertuples()):
        text = (RAW / "text" / f"{r.report:04d}.txt").read_text(errors="replace")
        text = re.sub(r"https?://\S+|www\.\S+|\b[\w-]+(?:\.[\w-]+)*\.(?:com|org|net|io|ru|cn|jp|kr|it|co|blog|eu)\b\S*", "[link]", text)
        flat = re.sub(r"\s+", " ", text)
        ioc = len(set(x.lower() for x in IOC.findall(flat)))
        mine = [a for a in {r.group, r.name_in_corpus, *alias.get(r.group, [])} if len(a) > 2]
        own = re.compile("|".join(re.escape(a) for a in mine), re.I)
        sents = [s for s in re.split(r"(?<=[.!?。！？])\s+", flat) if 25 < len(s)]
        score = []
        for i, s in enumerate(sents):
            p, c, o = bool(place.search(s)), len(set(m.lower() for m in cue.findall(s))), bool(own.search(s))
            score.append((3 * bool(strong.search(s)) + 3 * p + min(c, 3) + 2 * o + (2 if re.search(r"attribut|sponsor|speaking|based in|nexus|native language|time ?zone", s, re.I) else 0)) * (p or (o and c > 1) or bool(re.search(r"attribut|sponsor", s, re.I))))
        best = sorted(sorted(range(len(sents)), key=lambda i: (-score[i], i))[:10])
        cut = [sents[i][:360] for i in best if score[i] > 0]
        item = dict(id=int(k), group=r.group, also_called=sorted(mine)[:12], opening=mask.sub("[PUBLISHER]", flat[:500]), sentences=[mask.sub("[PUBLISHER]", s) for s in cut])
        items.append(item)
        auto.append(dict(id=int(k), report=r.report, group=r.group, publisher=r.publisher, date=r.date, words=len(flat.split()), indicators=ioc, group_mentions=len(own.findall(flat))))
    OUT.mkdir(exist_ok=True)
    items.sort(key=lambda x: x["id"])
    parts = np.array_split(np.arange(len(items)), 6)
    for j, p in enumerate(parts):
        (OUT / f"batch_{j}.jsonl").write_text("\n".join(json.dumps(items[i], ensure_ascii=False) for i in p) + "\n")
    again = sorted(rng.choice(len(items), size=round(.15 * len(items)), replace=False))
    (OUT / "batch_again.jsonl").write_text("\n".join(json.dumps(items[i], ensure_ascii=False) for i in again) + "\n")
    pd.DataFrame(auto).sort_values("id").to_csv(OUT / "key.csv", index=False)
    print(len(items), "items; words in excerpts", sum(len(" ".join(x["sentences"]).split()) for x in items), "; no sentences", sum(not x["sentences"] for x in items), "; second coding", len(again))


if __name__ == "__main__":
    main()
