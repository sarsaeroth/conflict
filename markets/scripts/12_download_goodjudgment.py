"""Markets step 12: download the Good Judgment Project archive.

A download, like steps 01, 02, 04, 06 and 11, but of a fixed archive: each file is checked
against the checksum below, so a re-run gives the same bytes. The project ran forecasting
tournaments from 2011 to 2015 for a US intelligence research programme. Thousands of
volunteers were assigned to make forecasts alone, in teams, or in prediction markets, all on the
same questions. Licence: CC0 (public domain). Source: Harvard Dataverse, doi:10.7910/DVN/BPCDH5.

Writes data/raw/goodjudgment/. Only ifps.csv (the questions) and the readmes are tracked; the
forecast and trade files are git-ignored for size (about 400 MB).
"""
from __future__ import annotations

import hashlib
import time
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "goodjudgment"
URL = "https://dataverse.harvard.edu/api/access/datafile/{}?format=original"
# Dataverse file id, name here, MD5 of the file as first downloaded on 2026-12-15
FILES = [
    (2917330, "ifps.csv", "5c703d02284f8b563399967c554f1417"),
    (2917338, "readme_markets.txt", "e924167296441e0777f68b137411c8b9"),
    (2917350, "readme_survey.txt", "304832fa3e6b06861897f31eda69ba1f"),
    (2917339, "pm_transactions.batch.notrain.yr4.csv", "3d16f3b0547cfbd82fc97104e916896c"),
    (2917340, "pm_transactions.batch.train.yr4.csv", "5ae261726fcbf0ab44cbbe95c2f1116b"),
    (2917341, "pm_transactions.control.yr4.csv", "349878a1ce7b42f16d200c4bb56c8d9e"),
    (2917342, "pm_transactions.inkling.yr3.csv", "7a6d878e2eb48bffd1d414c99670c3d1"),
    (2917343, "pm_transactions.lum1.yr2.csv", "8587390bf4d5a00908b956b6e7b8afcc"),
    (2917344, "pm_transactions.lum1.yr3.csv", "103e48aadbec6477e24dc18dcf1c59a2"),
    (2917347, "pm_transactions.lum2a.yr3.csv", "137e20854c2c0cef974fe37dcc4316b6"),
    (2917345, "pm_transactions.lum2.yr2.csv", "fba072b21aa0482bb08f8ce4d85f94d4"),
    (2917346, "pm_transactions.lum2.yr3.csv", "ad99afa43eb6a7e344b458ad67ade1d2"),
    (2917348, "pm_transactions.supers.yr4.csv", "ad97c279d951eef162c302d03d6840c8"),
    (2917349, "pm_transactions.teams.yr4.csv", "7d809adcd452e99990e7ee018232cfc3"),
    (2917351, "survey_fcasts.yr1.csv", "091ae92c90ec426772ea784a906d7ddb"),
    (2917352, "survey_fcasts.yr2.csv", "528d1bfbff2ab8da6ba2b599b3b80e26"),
    (2917353, "survey_fcasts.yr3.csv", "e5837d12b2a17d3ffd0f0bf1f46e61b0"),
    (2917354, "survey_fcasts.yr4.csv", "47041be832baed547963c0ffd0d71a9d"),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for file_id, name, md5 in FILES:
        path = OUT / name
        if path.exists() and hashlib.md5(path.read_bytes()).hexdigest() == md5:
            print(f"{name}: already here")
            continue
        for attempt in range(5):
            try:
                request = urllib.request.Request(URL.format(file_id), headers={"User-Agent": "research-script"})
                with urllib.request.urlopen(request, timeout=900) as r:
                    data = r.read()
                break
            except Exception:  # noqa: BLE001 - retry any network failure, then give up loudly
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        if hashlib.md5(data).hexdigest() != md5:
            raise SystemExit(f"{name}: checksum differs from the copy this analysis used")
        path.write_bytes(data)
        print(f"{name}: {len(data):,} bytes")


if __name__ == "__main__":
    main()
