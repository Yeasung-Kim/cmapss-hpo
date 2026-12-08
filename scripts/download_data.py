"""Download NASA C-MAPSS into data/raw and verify the FD001 files.

    python scripts/download_data.py

If the download is blocked, get CMAPSSData.zip from
https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data , unzip the .txt files
into data/raw/, and run this script again to verify them.
"""
from __future__ import annotations

import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cmapss_hpo import config  # noqa: E402
from cmapss_hpo.data import file_sha256  # noqa: E402

URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
RAW = ROOT / "data" / "raw"
SHA256 = config.DATA_SHA256["FD001"]


def verify() -> bool:
    ok = True
    for name, expected in SHA256.items():
        path = RAW / name
        if not path.exists():
            print(f"  missing  {name}")
            ok = False
        elif file_sha256(path) != expected:
            print(f"  MISMATCH {name} (not the NASA release file)")
            ok = False
        else:
            print(f"  ok       {name}")
    return ok


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / "CMAPSSData.zip"
        print(f"downloading {URL} ...")
        urllib.request.urlretrieve(URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            for name in z.namelist():
                if name.endswith(".txt") and "/" not in name and ".." not in name:
                    z.extract(name, RAW)


def main() -> int:
    if not all((RAW / n).exists() for n in SHA256):
        try:
            download()
        except Exception as e:  # network blocked, proxy, ...
            print(f"download failed: {e}\n{__doc__}")
            return 1
    print(f"verifying {RAW}")
    ok = verify()
    print("FD001 files verified." if ok else "Verification failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
