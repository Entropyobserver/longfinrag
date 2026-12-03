"""Inventory the annual-report PDFs listed in a versioned source manifest."""

import argparse
import csv
import hashlib
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

PROJECT = Path(__file__).resolve().parents[4]
WORKSPACE = PROJECT.parents[1]
PDF_DIR = WORKSPACE / "data/reports/en"
MANIFEST = PROJECT / "release/source_manifest.csv"
OUTPUT = PROJECT / "results/01_data_preparation/00_pdf_extraction/01_audit/pdf_inventory.csv"
REQUIRED = ("document_id", "company", "year", "filename", "sha256")


def inspect_report(report, created_at):
    path = PDF_DIR / report["filename"]
    if path.name != report["filename"] or path.suffix.lower() != ".pdf":
        raise ValueError(f"Invalid PDF filename: {report['filename']}")

    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    checksum = digest.hexdigest()
    expected = report["sha256"].lower()
    if checksum != expected:
        raise ValueError(f"{path.name}: SHA-256 expected {expected}, found {checksum}. "
                         "Review the source and evidence before updating the manifest.")

    with pymupdf.open(str(path)) as pdf:
        if pdf.needs_pass or not len(pdf):
            raise ValueError(f"{path.name}: encrypted or empty PDF")
        pages = len(pdf)
        # Keep the original three-page text check comparable with earlier runs.
        sample = "\n".join(pdf[i].get_text("text") or "" for i in range(min(3, pages)))

    return {
        "document_id": report["document_id"], "company": report["company"],
        "report_year": int(report["year"]),
        "pdf_path": path.relative_to(WORKSPACE).as_posix(), "sha256": checksum,
        "file_size_mb": round(path.stat().st_size / 2**20, 2), "page_count": pages,
        "has_text_layer": len(sample.strip()) > 50, "scanned_page_count": "",
        "status": "ok", "tool": "PyMuPDF", "tool_version": pymupdf.VersionBind,
        "pipeline_version": "pdf_inventory_v2", "created_at": created_at,
    }


def load_manifest(manifest):
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, strict=True)
        missing = set(REQUIRED) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing manifest columns: {', '.join(sorted(missing))}")
        reports = []
        errors = []
        for row in reader:
            report = {key: (row[key] or "").strip() for key in REQUIRED}
            blank = [key for key, value in report.items() if not value]
            if blank:
                errors.append(f"line {reader.line_num}: missing {', '.join(blank)}")
            elif None in row:
                errors.append(f"line {reader.line_num}: extra fields")
            elif not report["year"].isascii() or not (report["year"].isdigit() and len(report["year"]) == 4):
                errors.append(f"line {reader.line_num}: invalid year {report['year']!r}")
            else:
                reports.append(report)
        if errors:
            raise ValueError("Invalid manifest:\n" + "\n".join(errors))
    if not reports:
        raise ValueError("The source manifest is empty")
    for field in ("document_id", "filename"):
        values = [report[field].strip() for report in reports]
        if not all(values) or len(values) != len(set(values)):
            raise ValueError(f"Missing or duplicate {field} in the manifest")
    return reports


def write_csv(output, rows):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        pending = Path(tmp) / output.name
        with pending.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        if os.name == "posix" and output.exists():
            pending.chmod(output.stat().st_mode & 0o777)
        pending.replace(output)


def build_inventory(manifest, output):
    if output.suffix.lower() != ".csv" or output.resolve() in {manifest.resolve(), MANIFEST.resolve()}:
        raise ValueError("Choose an output CSV other than the source manifest")
    if manifest.resolve() != MANIFEST.resolve() and output.resolve() == OUTPUT.resolve():
        raise ValueError("Use a separate --output for a different manifest")
    reports = load_manifest(manifest)
    listed = {r["filename"] for r in reports}
    extra = sorted(p.name for p in PDF_DIR.iterdir()
                   if p.is_file() and p.suffix.lower() == ".pdf" and p.name not in listed)
    if extra:
        print(f"Warning: unlisted PDFs ignored: {', '.join(extra)}", file=sys.stderr)

    created_at = datetime.now(timezone.utc).isoformat()
    rows, errors = [], []
    for report in reports:
        try:
            rows.append(inspect_report(report, created_at))
        except (OSError, ValueError, RuntimeError) as error:
            errors.append(f"{report['document_id']}: {error}")
    if errors:
        raise ValueError("Failed reports:\n" + "\n".join(errors))
    write_csv(output, rows)
    print(f"{len(rows)} reports, {sum(r['page_count'] for r in rows)} pages: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        build_inventory(args.manifest, args.output)
    except (OSError, ValueError, csv.Error, RuntimeError) as error:
        parser.exit(1, f"Inventory not written: {error}\n")
