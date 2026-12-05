#!/usr/bin/env python3
"""Download Ninapro DB2 preprocessed MATLAB files (same Delsys 12ch / 2 kHz as DB3)."""

from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://ninapro.hevs.ch/files/DB2_Preproc"
SUBJECTS = range(1, 41)


def _progress(block_num: int, block_size: int, total_size: int) -> None:
    downloaded = block_num * block_size
    if total_size <= 0:
        print(f"\r{downloaded / 1e6:.1f} MB", end="", flush=True)
        return
    pct = min(100.0, 100.0 * downloaded / total_size)
    print(f"\r{pct:5.1f}%  {downloaded / 1e6:7.1f}/{total_size / 1e6:.1f} MB", end="", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--raw-dir", type=Path, default=root / "data" / "raw_db2")
    parser.add_argument("--out-dir", type=Path, default=root / "data" / "ninapro_db2")
    parser.add_argument("--subjects", default="1-40")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(root))
    from src.protocol import parse_subjects

    for subject in parse_subjects(args.subjects):
        dest_zip = args.raw_dir / f"DB2_s{subject}.zip"
        dest_dir = args.out_dir / f"s{subject}"
        dest_zip.parent.mkdir(parents=True, exist_ok=True)
        url = f"{BASE_URL}/DB2_s{subject}.zip"
        if dest_zip.exists() and dest_zip.stat().st_size > 0 and not args.force:
            print(f"s{subject}: already downloaded ({dest_zip.stat().st_size / 1e6:.0f} MB)")
        else:
            print(f"s{subject}: downloading {url}")
            urllib.request.urlretrieve(url, dest_zip, reporthook=_progress)
            print()
        dest_dir.mkdir(parents=True, exist_ok=True)
        mats = list(dest_dir.glob("*.mat")) + list(dest_dir.rglob("*.mat"))
        if mats and not args.force:
            print(f"s{subject}: already extracted ({len(mats)} .mat)")
            continue
        print(f"s{subject}: extracting {dest_zip.name}")
        with zipfile.ZipFile(dest_zip) as zf:
            zf.extractall(dest_dir)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
