"""Summarize the human gold audit for PDF extraction quality.

This script does not overwrite annotation files. It reads the filled gold
templates and reports how much of the 100-page extraction audit is currently
usable for paper reporting and downstream quality checks.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[4]
GOLD_DIR = PROJECT_ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "03_gold"
RESULT_DIR = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "03_gold"
OUT = RESULT_DIR / "gold_evaluation_summary.csv"
OUT_JSON = RESULT_DIR / "gold_evaluation_summary.json"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def bool_value(value: str) -> bool | None:
    normalized = value.strip().lower()
    if normalized in {"true", "yes", "1"}:
        return True
    if normalized in {"false", "no", "0"}:
        return False
    return None


def write_metric(writer: csv.DictWriter, metric: str, value: object, notes: str = "") -> None:
    writer.writerow({"metric": metric, "value": value, "notes": notes})


def main() -> None:
    pages = read_csv(GOLD_DIR / "gold_pages.csv")
    text_rows = read_jsonl(GOLD_DIR / "gold_text.jsonl")
    layout_rows = read_jsonl(GOLD_DIR / "gold_layout.jsonl")
    table_rows = read_jsonl(GOLD_DIR / "gold_tables.jsonl")
    visual_rows = read_csv(GOLD_DIR / "gold_visual_labels.csv")

    page_status = Counter(row.get("annotation_status", "").strip().lower() or "blank" for row in pages)
    page_types = Counter(row.get("page_type", "").strip() or "unknown" for row in pages)

    text_annotated = [row for row in text_rows if row.get("annotator_id")]
    numeric_token_count = sum(len(row.get("gold_numeric_tokens", [])) for row in text_annotated)
    paragraph_count = sum(len(row.get("gold_paragraphs", [])) for row in text_annotated)

    layout_annotated = [row for row in layout_rows if row.get("annotator_id")]
    table_annotated = [row for row in table_rows if row.get("annotator_id")]

    visual_annotated = [row for row in visual_rows if row.get("annotator_id")]
    visual_candidates = [row for row in visual_annotated if bool_value(row.get("visual_candidate", "")) is True]
    visual_types = Counter(row.get("visual_type", "").strip().lower() or "blank" for row in visual_annotated)

    report = {
        "gold_pages": len(pages),
        "page_annotation_status": dict(page_status),
        "page_type_counts": dict(page_types),
        "text_annotations_completed": len(text_annotated),
        "gold_numeric_tokens_total": numeric_token_count,
        "gold_paragraphs_total": paragraph_count,
        "layout_annotations_completed": len(layout_annotated),
        "table_annotations_completed": len(table_annotated),
        "visual_annotations_completed": len(visual_annotated),
        "visual_candidate_true": len(visual_candidates),
        "visual_type_counts": dict(visual_types),
        "status": "complete_for_text_visual_audit" if len(text_annotated) == len(pages) and len(visual_annotated) == len(pages) else "partial",
    }

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["metric", "value", "notes"])
        writer.writeheader()
        write_metric(writer, "status", report["status"])
        write_metric(writer, "gold_pages", len(pages))
        write_metric(writer, "pages_marked_done", page_status.get("done", 0))
        write_metric(writer, "text_annotations_completed", len(text_annotated))
        write_metric(writer, "gold_numeric_tokens_total", numeric_token_count)
        write_metric(writer, "gold_paragraphs_total", paragraph_count)
        write_metric(writer, "layout_annotations_completed", len(layout_annotated), "0 means the layout template has not been filled.")
        write_metric(writer, "table_annotations_completed", len(table_annotated), "0 means the table template has not been filled.")
        write_metric(writer, "visual_annotations_completed", len(visual_annotated))
        write_metric(writer, "visual_candidate_true", len(visual_candidates))
        for page_type, count in sorted(page_types.items()):
            write_metric(writer, f"page_type:{page_type}", count)
        for visual_type, count in sorted(visual_types.items()):
            write_metric(writer, f"visual_type:{visual_type}", count)

    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    print(f"Wrote gold evaluation summary to {OUT}")


if __name__ == "__main__":
    main()
