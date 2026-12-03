#!/usr/bin/env python3
"""Build the source manifest and source-text-free public benchmark JSONL."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/01_data_preparation/01_benchmark_generation/10_qa_audit_replacement/benchmark_candidate_720.jsonl"
REPORTS = ROOT.parents[1] / "data/reports/en"
RELEASE = ROOT / "release"
OUTPUT = RELEASE / "data/longfinrag_v1.0.jsonl"
MANIFEST = RELEASE / "source_manifest.csv"
ARCHIVE_URL = "https://www.equinor.com/investors/annual-reports-archive"
CDN_BASE = "https://cdn.sanity.io/files/h61q9gi9/global"

PUBLIC_FIELDS = (
    "question_id", "company", "report_year", "document_id", "question",
    "answer", "is_answerable", "question_type", "difficulty", "answer_type",
    "evidence_modality", "evidence_scope", "constraints", "dataset_version",
)
EVIDENCE_FIELDS = ("unit_id", "object_id", "page", "object_type", "page_type")
NEGATIVE_FIELDS = ("unit_id", "object_id", "page", "reason")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha1(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def project(entry: dict, fields: tuple[str, ...]) -> dict:
    return {field: entry[field] for field in fields if field in entry}


def main() -> None:
    RELEASE.joinpath("data").mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines() if line.strip()]
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            public = project(row, PUBLIC_FIELDS)
            public["evidence"] = [project(item, EVIDENCE_FIELDS) for item in row.get("evidence", [])]
            public["hard_negatives"] = [project(item, NEGATIVE_FIELDS) for item in row.get("hard_negatives", [])]
            public["dataset_version"] = "1.0.0-rc2"
            handle.write(json.dumps(public, ensure_ascii=False) + "\n")

    report_rows = []
    companies = {row["document_id"]: row["company"] for row in rows}
    for year in range(2010, 2025):
        path = REPORTS / f"{year}_annual_report_equinor.pdf"
        if not path.exists():
            raise FileNotFoundError(path)
        source_sha1 = sha1(path)
        report_rows.append({
            "document_id": f"equinor_{year}_annual_report",
            "year": year,
            "language": "en",
            "filename": path.name,
            "bytes": path.stat().st_size,
            "sha1": source_sha1,
            "sha256": sha256(path),
            "download_url": f"{CDN_BASE}/{source_sha1}.pdf",
            "official_archive_url": ARCHIVE_URL,
            "company": companies[f"equinor_{year}_annual_report"],
        })
    with MANIFEST.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=report_rows[0].keys())
        writer.writeheader()
        writer.writerows(report_rows)
    print(json.dumps({"items": len(rows), "output": str(OUTPUT), "reports": len(report_rows), "manifest": str(MANIFEST)}, indent=2))


if __name__ == "__main__":
    main()
