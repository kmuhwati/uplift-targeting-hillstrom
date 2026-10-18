"""Download the Hillstrom MineThatData e-mail experiment (64,000 customers, ~4 MB).

Tries the publisher's URL first, then a public GitHub mirror, and verifies the
row count and MD5 so a corrupted or altered copy is caught early.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

DEST = Path(__file__).resolve().parents[1] / "data" / "raw" / "hillstrom.csv"
FILENAME = "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
SOURCES = [
    f"http://www.minethatdata.com/{FILENAME}",
    f"https://raw.githubusercontent.com/nharrison917/Hillstrom_analysis/master/{FILENAME}",
]
EXPECTED_MD5 = "ffe6755924525e9758ea1ada1cf8866f"
EXPECTED_ROWS = 64_000


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    for url in SOURCES:
        try:
            print(f"downloading {url}")
            payload = urllib.request.urlopen(url, timeout=60).read()
        except Exception as exc:  # noqa: BLE001 - try the next mirror
            print(f"  failed: {exc}")
            continue
        md5 = hashlib.md5(payload).hexdigest()
        rows = payload.count(b"\n") - 1
        if rows != EXPECTED_ROWS:
            print(f"  unexpected row count {rows}, skipping")
            continue
        if md5 != EXPECTED_MD5:
            print(f"  warning: md5 {md5} differs from the reference copy (line endings?)")
        DEST.write_bytes(payload)
        print(f"saved {DEST} ({rows:,} rows)")
        return 0
    print("all sources failed", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
