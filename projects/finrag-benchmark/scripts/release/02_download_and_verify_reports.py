#!/usr/bin/env python3
"""Download missing source reports from official URLs and verify their hashes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
IS_PUBLIC_SNAPSHOT = (ROOT / "manifests/source_manifest.csv").is_file()
MANIFEST = (
    ROOT / "manifests/source_manifest.csv"
    if IS_PUBLIC_SNAPSHOT
    else ROOT / "release/source_manifest.csv"
)
REPORTS = (
    ROOT / "data/reports/en"
    if IS_PUBLIC_SNAPSHOT
    else ROOT.parents[1] / "data/reports/en"
)


def file_hash(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path: Path, row: dict[str, str]) -> None:
    if path.stat().st_size != int(row["bytes"]):
        raise ValueError(f"size mismatch: {path}")
    for algorithm in ("sha1", "sha256"):
        if file_hash(path, algorithm) != row[algorithm]:
            raise ValueError(f"{algorithm} mismatch: {path}")


def download(url: str, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "LongFinRAG/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true", help="Do not download missing files.")
    args = parser.parse_args()

    rows = list(csv.DictReader(MANIFEST.open(encoding="utf-8")))
    REPORTS.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    for row in rows:
        path = REPORTS / row["filename"]
        if not path.exists():
            if args.verify_only:
                raise FileNotFoundError(path)
            print(f"Downloading {row['year']}: {row['download_url']}")
            download(row["download_url"], path)
            downloaded += 1
        verify(path, row)
    print(f"Verified {len(rows)} reports; downloaded {downloaded} missing files.")


if __name__ == "__main__":
    main()
