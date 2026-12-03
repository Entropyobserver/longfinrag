"""Measure page text, embedded images and table candidates in verified PDFs.

Text-status and OCR flags are legacy screening rules, not quality judgments.
Excerpts are internal working data, not a source-text-free public release.
"""

import argparse
import csv
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[4]
WORKSPACE = PROJECT_ROOT.parents[1]
INVENTORY = PROJECT_ROOT / "results/01_data_preparation/00_pdf_extraction/01_audit/pdf_inventory.csv"
OUTPUT = INVENTORY.with_name("page_text_layer_audit.csv")
NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?%?")
LOW_TEXT_CHARS = 80  # Legacy screening threshold; retained for comparison.
FIELDS = [
    "document_id", "report_year", "sha256", "page", "text_chars",
    "numeric_token_count", "text_excerpt", "image_count", "image_area_ratio",
    "table_candidate_count", "table_candidate_bboxes", "table_detection_method",
    "text_layer_status", "ocr_required", "tool", "tool_version",
    "pipeline_version", "created_at",
]


def numeric_count(text):
    # Spaces separate numbers; space-grouped thousands may be counted separately.
    return len(NUMBER.findall(text))


def load_inventory(path):
    required = {"document_id", "report_year", "pdf_path", "sha256", "page_count", "status"}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, strict=True)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing inventory columns: {sorted(missing)}. Run script 01 first.")
        reports = list(reader)
    if not reports:
        raise ValueError("The inventory is empty")
    ids = set()
    for line, report in enumerate(reports, start=2):
        if any(not (report.get(key) or "").strip() for key in required) or None in report:
            raise ValueError(f"Inventory line {line}: missing values or extra fields")
        if report["document_id"] in ids:
            raise ValueError(f"Duplicate document_id: {report['document_id']}")
        ids.add(report["document_id"])
        if report["status"] != "ok" or int(report["page_count"]) <= 0:
            raise ValueError(f"Inventory line {line}: report did not pass file inspection")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", report["sha256"]):
            raise ValueError(f"Inventory line {line}: invalid SHA-256")
    return reports


def inspect_page(page):
    text = page.get_text("text") or ""
    images = page.get_images(full=True)
    # Candidates only: line-based detection can miss tables or flag chart regions.
    tables = page.find_tables(strategy="lines").tables
    table_boxes = [[round(value, 2) for value in table.bbox] for table in tables]
    image_area = sum(box.width * box.height for image in images
                     for box in page.get_image_rects(image[0]))
    chars = len(text.strip())
    status = ("image_only_or_scanned" if chars == 0 else
              "low_text_layer" if chars < LOW_TEXT_CHARS else "native_text_available")
    return {
        "page": page.number + 1, "text_chars": chars,
        "numeric_token_count": numeric_count(text),
        "text_excerpt": re.sub(r"\s+", " ", text).strip()[:2000],
        "image_count": len(images),
        "table_candidate_count": len(table_boxes),
        "table_candidate_bboxes": json.dumps(table_boxes),
        "table_detection_method": "pymupdf.find_tables:lines",
        "image_area_ratio": round(min(1.0, image_area / max(1.0, page.rect.get_area())), 4),
        "text_layer_status": status, "ocr_required": status != "native_text_available",
    }


def audit_report(report, created_at):
    path = WORKSPACE / report["pdf_path"]
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        checksum = digest.hexdigest()
    if checksum != report["sha256"].lower():
        raise ValueError(f"PDF changed: expected SHA-256 {report['sha256']}, found {checksum}")

    rows, errors = [], []
    with pymupdf.open(str(path)) as pdf:
        if pdf.needs_pass or len(pdf) != int(report["page_count"]):
            raise ValueError("Encrypted PDF or page count differs from inventory")
        for page in pdf:
            try:
                rows.append({
                    "document_id": report["document_id"], "report_year": report["report_year"],
                    "sha256": checksum, **inspect_page(page), "tool": "PyMuPDF",
                    "tool_version": pymupdf.VersionBind,
                    "pipeline_version": "page_audit_v3", "created_at": created_at,
                })
            except Exception as error:
                errors.append(f"page {page.number + 1}: {error}")
    if errors:
        raise ValueError("\n".join(errors))
    return rows


def write_csv(output, rows):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        pending = Path(tmp) / output.name
        with pending.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        if os.name == "posix" and output.exists():
            pending.chmod(output.stat().st_mode & 0o777)
        pending.replace(output)


def main(inventory=INVENTORY, output=OUTPUT):
    if output.suffix.lower() != ".csv" or output.resolve() == inventory.resolve():
        raise ValueError("Choose an output CSV other than the inventory")
    if inventory.resolve() != INVENTORY.resolve() and output.resolve() == OUTPUT.resolve():
        raise ValueError("Use a separate --output for a different inventory")
    reports = load_inventory(inventory)
    rows, errors = [], []
    created_at = datetime.now(timezone.utc).isoformat()
    for report in reports:
        try:
            rows.extend(audit_report(report, created_at))
        except (OSError, ValueError, RuntimeError) as error:
            errors.append(f"{report['document_id']}: {error}")
    if errors:
        raise ValueError("Page audit not written:\n" + "\n".join(errors))
    write_csv(output, rows)
    print(f"{len(reports)} reports, {len(rows)} pages: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        main(args.inventory, args.output)
    except (OSError, ValueError, csv.Error, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
