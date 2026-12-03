"""Classify pages into broad annual-report page types."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
AUDIT = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "01_audit" / "page_text_layer_audit.csv"
LAYOUT_BLOCKS = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "02_extract" / "layout_blocks.jsonl"
OUT = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "01_audit" / "page_classification.csv"


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_page_texts(path: Path) -> dict[tuple[str, str], str]:
    if not path.exists():
        return {}
    parts = defaultdict(list)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            block = json.loads(line)
            text = clean_text(block.get("text", ""))
            if text:
                key = (str(block.get("document_id", "")), str(block.get("page", "")))
                parts[key].append(text)
    return {key: " ".join(values)[:4000] for key, values in parts.items()}


def as_int(value: str) -> int:
    try:
        return int(float(value))
    except Exception:
        return 0


def as_float(value: str) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def looks_like_cross_reference(text: str, numbers: int) -> bool:
    lowered = clean_text(text)
    if "cross reference to form 20-f" in lowered:
        return True
    if "form 20-f" not in lowered:
        return False

    item_count = len(re.findall(r"\bitem\s+\d+[a-z]?\b", lowered))
    section_refs = len(re.findall(r"\b\d+(?:\.\d+){1,3}\b", lowered))
    has_mapping_terms = "sections" in lowered or "n/a" in lowered
    return item_count >= 5 and section_refs >= 8 and has_mapping_terms and numbers >= 40


def classify(row: dict, page_text: str = "") -> str:
    page = as_int(row["page"])
    text_chars = as_int(row["text_chars"])
    numbers = as_int(row["numeric_token_count"])
    image_ratio = as_float(row["image_area_ratio"])
    status = row["text_layer_status"]
    text = row.get("text_excerpt", "") or page_text

    if status in {"low_text_layer", "image_only_or_scanned", "extraction_failed"}:
        return "low_text_or_scanned"
    if page <= 5:
        return "front_matter"
    if looks_like_cross_reference(text, numbers):
        return "cross_reference"
    if image_ratio >= 0.18:
        return "figure_or_chart_candidate"
    if numbers >= 140:
        return "financial_statement"
    if numbers >= 60:
        return "table_heavy"
    if text_chars >= 2500 and numbers >= 20:
        return "mixed_layout"
    if text_chars >= 1200:
        return "text_heavy"
    if numbers >= 20:
        return "numeric_heavy"
    return "notes_page"


def main() -> None:
    if not AUDIT.exists():
        raise FileNotFoundError(f"Run 02_audit_pages.py first: {AUDIT}")

    page_texts = read_page_texts(LAYOUT_BLOCKS)
    rows = []
    for row in read_csv(AUDIT):
        out = dict(row)
        key = (row.get("document_id", ""), row.get("page", ""))
        out["text_excerpt"] = row.get("text_excerpt", "") or page_texts.get(key, "")[:2000]
        out["page_type"] = classify(row, page_texts.get(key, ""))
        rows.append(out)

    fields = [
        "document_id", "report_year", "page", "page_type", "text_chars",
        "numeric_token_count", "text_excerpt", "image_count", "image_area_ratio",
        "text_layer_status", "ocr_required", "tool", "tool_version",
        "pipeline_version", "created_at",
    ]
    for field in ("sha256", "table_candidate_count", "table_candidate_bboxes", "table_detection_method"):
        if any(field in row for row in rows):
            fields.append(field)
    write_csv(OUT, rows, fields)
    print(f"Wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()



