"""Fetch the texts of threat reports on hacking groups that at least two publishers wrote about.

The list of reports comes from Yuldoshkhujaev et al. (2025). Only zenodo.org and github.com are contacted, never a
publisher's own site. PDFs are untrusted: they are only passed to pdftotext. Writes report_list.csv (one row per report and group).
"""
import csv
import hashlib
import json
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "vendor_reports"
ZENODO = "https://zenodo.org/api/records/16869733/files/{}.csv/content"
MD5 = {"Information_Retrieved_Collection": "8bf1ee7d029739421d5ad345e3dedc0e", "Threat_Actor_Collection": "08201784b70e3043ecfba11edcd49d51"}
HOSTS = {"zenodo.org", "github.com"}
csv.field_size_limit(10**9)


def fetch(url, path):
    assert urlsplit(url).hostname in HOSTS, url
    path.parent.mkdir(parents=True, exist_ok=True)
    # curl may follow GitHub's redirect to its own raw file host, over https only
    r = subprocess.run(["curl", "-sSL", "--proto-redir", "=https", "-m", "180", "--fail", "-A", "research-script", "-o", str(path), url], capture_output=True, text=True)
    if r.returncode:
        path.unlink(missing_ok=True)
    return r.returncode == 0


def key(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def main():
    for name, md5 in MD5.items():
        p = RAW / "corpus" / f"{name}.csv"
        if not p.exists():
            fetch(ZENODO.format(name), p)
        assert hashlib.md5(p.read_bytes()).hexdigest() == md5, name
    reports = pd.read_csv(RAW / "corpus/Information_Retrieved_Collection.csv", keep_default_na=False, encoding_errors="replace")
    actors = pd.read_csv(RAW / "corpus/Threat_Actor_Collection.csv", keep_default_na=False, encoding_errors="replace")
    alias, listed = {}, {}
    for o in json.loads((ROOT / "extension/data/attack_enterprise.json").read_text())["objects"]:
        if o["type"] == "intrusion-set" and not o.get("revoked"):
            for a in [o["name"], *o.get("aliases", [])]:
                alias.setdefault(key(a), o["name"])
    for t in actors.itertuples():
        for a in [t[1], *t[2].split(",")]:
            if key(a):
                listed.setdefault(key(a), (t[1], t[3]))
    rows = []
    for i, r in reports.iterrows():
        seen = set()
        for a in r["Threat_actor"].split(","):
            if key(a):
                g = alias.get(key(a)) or listed.get(key(a), (a.strip(), ""))[0]
                if g not in seen:
                    seen.add(g)
                    rows.append(dict(report=i, group=g, name_in_corpus=a.strip(), group_country=listed.get(key(a), listed.get(key(g), ("", "")))[1],
                                     publisher=r["Source"], date=r["Date"], url=r["Download_url"]))
    d = pd.DataFrame(rows)
    pubs = defaultdict(set)
    for g, p in zip(d.group, d.publisher):
        pubs[g].add(p)
    d = d[d.group.map(lambda g: len(pubs[g]) >= 2)].copy()
    (RAW / "text").mkdir(exist_ok=True)
    status = {}
    for rep, url in d.drop_duplicates("report")[["report", "url"]].itertuples(index=False):
        pdf, txt = RAW / "pdf" / f"{rep:04d}.pdf", RAW / "text" / f"{rep:04d}.txt"
        if urlsplit(url).hostname != "github.com" or not url.lower().endswith(".pdf"):
            status[rep] = "elsewhere"
            continue
        if not pdf.exists():
            if not fetch(url, pdf):
                status[rep] = "missing"
                continue
            time.sleep(.3)
        if not txt.exists():
            subprocess.run(["pdftotext", "-q", str(pdf), str(txt)], stdin=subprocess.DEVNULL, timeout=120)
        status[rep] = "text" if txt.exists() and len(txt.read_text(errors="replace").split()) > 150 else "no text"
    d["status"] = d.report.map(status)
    d.to_csv(RAW / "report_list.csv", index=False)
    print(d.drop_duplicates("report").status.value_counts().to_string(), "\ngroups with text from 2+ publishers:",
          int((d[d.status == "text"].groupby("group").publisher.nunique() >= 2).sum()))


if __name__ == "__main__":
    main()
