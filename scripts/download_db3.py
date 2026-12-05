#!/usr/bin/env python3
"""Download and extract Ninapro DB3 preprocessed MATLAB files."""

from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://ninapro.hevs.ch/files/db3_Preproc"
SUBJECTS = range(1, 12)


def _progress(block_num: int, block_size: int, total_size: int) -> None:
    downloaded = block_num * block_size
    if total_size <= 0:
        print(f"\r{downloaded / 1e6:.1f} MB", end="", flush=True)
        return
    pct = min(100.0, 100.0 * downloaded / total_size)
    print(f"\r{pct:5.1f}%  {downloaded / 1e6:7.1f}/{total_size / 1e6:.1f} MB", end="", flush=True)


def download_subject(subject: int, dest_zip: Path, force: bool = False) -> Path:
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/s{subject}_0.zip"
    if dest_zip.exists() and dest_zip.stat().st_size > 0 and not force:
        print(f"s{subject}: already downloaded ({dest_zip.stat().st_size / 1e6:.0f} MB)")
        return dest_zip
    print(f"s{subject}: downloading {url}")
    urllib.request.urlretrieve(url, dest_zip, reporthook=_progress)
    print()
    return dest_zip


def extract_subject(dest_zip: Path, dest_dir: Path, force: bool = False) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    mats = list(dest_dir.glob("*.mat"))
    if mats and not force:
        print(f"{dest_dir.name}: already extracted ({len(mats)} .mat files)")
        return dest_dir
    print(f"{dest_dir.name}: extracting {dest_zip.name}")
    with zipfile.ZipFile(dest_zip) as zf:
        zf.extractall(dest_dir)
    return dest_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--raw-dir", type=Path, default=root / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=root / "data" / "ninapro_db3")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    for subject in SUBJECTS:
        zip_path = args.raw_dir / f"s{subject}.zip"
        extract_dir = args.out_dir / f"s{subject}"
        download_subject(subject, zip_path, force=args.force)
        extract_subject(zip_path, extract_dir, force=args.force)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
