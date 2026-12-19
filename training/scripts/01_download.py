"""Training step 01: fetch the replication files and the coup list this project uses and check them against the copies the analysis used.

Joyce, McLauchlin and Seymour (2024), Harvard Dataverse, CC0. Savage and Caverley (2017) and McLauchlin, Seymour and Boulanger Martel (2022), from the Journal of Peace Research's
replication page at PRIO: no licence is stated there, so the files stay out of git.
"""
from __future__ import annotations

import hashlib
import io
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
DATAVERSE = {"traintheworld.tab": (10534264, "2da19835aebe6e2025b58f9c3b8db3e3deea40271bbd14803199b2b72e8d9f3e"),
             "isq_replication.do": (10534263, "44ea6c1c6a5815ea96d82134b2d509fb799ae88b438522f78d1cec72b3a19610")}
PRIO = {"imet_1970_2009": ("https://files.prio.org/Journals/JPR/2017/54/4/Jesse Dillon Savage & Jonathan D Caverley.zip", "58858554e4be03b4dd6a1cc736de59d298206da9045f7e345a6a297bf94cd952",
                           {"JPR_Replication_files/imet.csv": "imet.csv", "JPR_Replication_files/Replication_code_jpr": "replication_code.R"}),
        "imtad": ("https://cdn.cloud.prio.org/files/fdb30f8f-72a1-4028-a9f8-0a88f601fc60/McLauchlin, Seymour and Boulanger Martel replication data and OA.zip", "cd66deb61906c299d117da3f0c71e58d527928c21a2f60c722abd0620c1180c5",
                  {"McLauchlin, Seymour & Boulanger Martel replication data and OA/IMTAD program-country-year data.dta": "imtad_program_country_year.dta",
                   "McLauchlin, Seymour & Boulanger Martel replication data and OA/JPR replication.do": "replication.do"})}


ARCHIVE = {"coups/powell_thyne_coups_final.txt": ("https://web.archive.org/web/20260214115316id_/https://www.uky.edu/~clthyn2/coup_data/powell_thyne_coups_final.txt",
                                                  "35fe8f0bc4788d905ef4d6ddb3a913469049299c6485c71b0ee7d80aec3a0b7a")}


def get(url: str) -> bytes:
    p = urllib.parse.urlsplit(url)
    url = urllib.parse.urlunsplit((p.scheme, p.netloc, urllib.parse.quote(p.path), p.query, ""))
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=300) as r:
        return r.read()


def main() -> None:
    folder = RAW / "train_the_world"
    folder.mkdir(parents=True, exist_ok=True)
    for name, (file_id, want) in DATAVERSE.items():
        path = folder / name
        if not path.exists():
            path.write_bytes(get(f"https://dataverse.harvard.edu/api/access/datafile/{file_id}?format=original"))
        if hashlib.sha256(path.read_bytes()).hexdigest() != want:
            raise SystemExit(f"{name}: differs from the copy this analysis used")
        print(name, "matches")
    for name, (url, want, members) in PRIO.items():
        folder = RAW / name
        folder.mkdir(parents=True, exist_ok=True)
        archive = folder / "archive.zip"
        if not archive.exists():
            archive.write_bytes(get(url))
        if hashlib.sha256(archive.read_bytes()).hexdigest() != want:
            raise SystemExit(f"{name}: differs from the copy this analysis used")
        with zipfile.ZipFile(io.BytesIO(archive.read_bytes())) as z:
            for member, out in members.items():
                (folder / out).write_bytes(z.read(member))
        print(name, "matches")
    for name, (url, want) in ARCHIVE.items():
        path = RAW / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(get(url))
        if hashlib.sha256(path.read_bytes()).hexdigest() != want:
            raise SystemExit(f"{name}: differs from the copy this analysis used")
        print(name, "matches")


if __name__ == "__main__":
    main()
