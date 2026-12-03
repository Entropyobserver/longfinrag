"""Build page-level quality judgments for the PDF extraction gold audit.

The output is a compact audit table with pass/fail/not_applicable decisions for
text, numeric tokens, reading order, table detection, visual labels, and an
overall page-level decision. These judgments are derived from the filled gold
audit files and extraction artifacts; rows whose source annotation is
Codex-assisted are marked accordingly.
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
OUT = RESULT_DIR / "gold_page_quality_judgments.csv"
OUT_JSON = RESULT_DIR / "gold_page_quality_summary.json"
SECOND_REVIEW = GOLD_DIR / "gold_annotations_p001_p100.csv"

NUMERIC_PAGE_TYPES = {"numeric_heavy", "table_heavy", "financial_statement", "mixed_layout", "notes_page"}
TABLE_REQUIRED_PAGE_TYPES = {"table_heavy", "financial_statement"}
TABLE_POSSIBLE_PAGE_TYPES = {"numeric_heavy", "mixed_layout", "notes_page"}
VISUAL_PAGE_TYPES = {"figure_or_chart_candidate"}
NEEDS_DISCUSSION = {"gold_p030", "gold_p037"}
ISSUE_FLAGS = {
    "gold_p001": "visual_content_missed",
    "gold_p015": "visual_content_missed",
    "gold_p029": "visual_content_missed",
    "gold_p049": "visual_content_missed",
    "gold_p002": "cross_reference_as_footer",
    "gold_p009": "cross_reference_as_footer",
    "gold_p016": "cross_reference_as_footer",
    "gold_p023": "cross_reference_as_footer",
    "gold_p030": "borderline_cross_reference_table_candidate",
    "gold_p037": "borderline_cross_reference_table_candidate",
    "gold_p072": "high_priority_footer_misclassification",
    "gold_p059": "toc_duplicate_page_numbers",
    "gold_p066": "toc_duplicate_page_numbers",
    "gold_p089": "artbox_template_shift",
    "gold_p095": "artbox_template_shift",
    "gold_p014": "reading_order_axis_labels_split",
    "gold_p020": "page_type_mismatch_content_usable",
    "gold_p035": "page_type_mismatch_content_usable",
    "gold_p048": "page_type_mismatch_content_usable",
    "gold_p086": "page_type_mismatch_content_usable",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def page_key(row: dict[str, Any]) -> tuple[str, int]:
    return row["document_id"], int(row["page"])


def bool_from_text(value: str) -> bool:
    return value.strip().lower() in {"true", "yes", "1"}


def note_has_problem(note: str, problem_words: set[str]) -> bool:
    lowered = note.lower()
    return any(word in lowered for word in problem_words)


def judge_text(text_row: dict[str, Any], page_type: str) -> str:
    paragraphs = text_row.get("gold_paragraphs", [])
    note = text_row.get("notes", "")
    if note_has_problem(note, {"main text missing", "text missing", "not captured", "unusable"}):
        return "fail"
    if paragraphs:
        return "pass"
    if page_type in {"cover_or_contact", "section_divider"}:
        return "not_applicable"
    return "fail"


def judge_numbers(text_row: dict[str, Any], page_type: str) -> str:
    numbers = text_row.get("gold_numeric_tokens", [])
    note = text_row.get("notes", "")
    lowered_note = note.lower()
    if (
        "numbers are section references" in lowered_note
        or "rather than financial values" in lowered_note
        or "no gold numeric tokens are recorded" in lowered_note
    ):
        return "not_applicable"
    if note_has_problem(note, {"important numbers missing", "numeric values missing", "numbers are wrong"}):
        return "fail"
    if numbers:
        return "pass"
    if page_type in NUMERIC_PAGE_TYPES:
        return "fail"
    return "not_applicable"


def judge_reading_order(layout_row: dict[str, Any], text_row: dict[str, Any], page_type: str) -> str:
    blocks = layout_row.get("gold_blocks", [])
    note = " ".join([layout_row.get("notes", ""), text_row.get("notes", "")]).lower()
    if note_has_problem(note, {"reading order wrong", "order is wrong", "unusable"}):
        return "fail"
    if blocks:
        return "pass"
    if page_type in {"cover_or_contact", "section_divider"}:
        return "not_applicable"
    return "fail"


def judge_table(table_row: dict[str, Any], text_row: dict[str, Any], page_type: str) -> str:
    tables = table_row.get("gold_tables", [])
    text_note = text_row.get("notes", "").lower()
    applicable = (
        page_type in TABLE_REQUIRED_PAGE_TYPES
        or bool(tables)
        or (page_type in TABLE_POSSIBLE_PAGE_TYPES and "table" in text_note)
    )
    if not applicable:
        return "not_applicable"
    if note_has_problem(text_note, {"table missing", "table not captured", "unusable"}):
        return "fail"
    if tables:
        return "pass"
    if "flattened" in text_note and "usable" in text_note:
        return "pass"
    if "table structure should be evaluated separately" in text_note:
        return "fail"
    return "fail"


def judge_visual(visual_row: dict[str, str], page_type: str) -> str:
    visual_candidate = bool_from_text(visual_row.get("visual_candidate", ""))
    visual_type = visual_row.get("visual_type", "").strip().lower()
    applicable = page_type in VISUAL_PAGE_TYPES or visual_candidate
    if not applicable:
        return "not_applicable"
    if visual_candidate and visual_type and visual_type != "none":
        return "pass"
    return "fail"


def overall(*values: str) -> str:
    required = [value for value in values if value != "not_applicable"]
    if not required:
        return "pass"
    return "fail" if "fail" in required else "pass"


def main() -> None:
    pages = read_csv(GOLD_DIR / "gold_pages.csv")
    text_by_key = {page_key(row): row for row in read_jsonl(GOLD_DIR / "gold_text.jsonl")}
    layout_by_key = {page_key(row): row for row in read_jsonl(GOLD_DIR / "gold_layout.jsonl")}
    table_by_key = {page_key(row): row for row in read_jsonl(GOLD_DIR / "gold_tables.jsonl")}
    visual_by_key = {page_key(row): row for row in read_csv(GOLD_DIR / "gold_visual_labels.csv")}
    second_review_by_id = {
        row["gold_page_id"]: row
        for row in read_csv(SECOND_REVIEW)
    } if SECOND_REVIEW.exists() else {}

    rows = []
    for page in pages:
        key = page_key(page)
        text_row = text_by_key.get(key, {})
        layout_row = layout_by_key.get(key, {})
        table_row = table_by_key.get(key, {})
        visual_row = visual_by_key.get(key, {})
        page_type = page.get("page_type", "")

        text_complete = judge_text(text_row, page_type)
        numbers_correct = judge_numbers(text_row, page_type)
        reading_order_correct = judge_reading_order(layout_row, text_row, page_type)
        table_detection_correct = judge_table(table_row, text_row, page_type)
        visual_label_correct = judge_visual(visual_row, page_type)
        overall_pass = overall(
            text_complete,
            numbers_correct,
            reading_order_correct,
            table_detection_correct,
            visual_label_correct,
        )

        reviewer = text_row.get("annotator_id") or visual_row.get("annotator_id") or "unknown"
        second_review = second_review_by_id.get(page["gold_page_id"], {})
        annotator_b = second_review.get("annotator_b", "").strip().lower()
        annotator_b_notes = second_review.get("annotator_b_notes", "")
        if page["gold_page_id"] in NEEDS_DISCUSSION:
            adjudicated_overall = "needs_discussion"
            adjudication_note = (
                "Borderline case: second reviewer rejected due to flattened cross-reference table, "
                "but the page is represented as a retrievable table_candidate rather than excluded footer text."
            )
        elif annotator_b in {"approve", "reject"}:
            adjudicated_overall = "pass" if annotator_b == "approve" else "fail"
            adjudication_note = annotator_b_notes
        else:
            adjudicated_overall = overall_pass
            adjudication_note = "No second-review label available; kept original quality judgment."

        rows.append({
            "gold_page_id": page["gold_page_id"],
            "document_id": page["document_id"],
            "report_year": page["report_year"],
            "page": page["page"],
            "page_type": page_type,
            "text_complete": text_complete,
            "numbers_correct": numbers_correct,
            "reading_order_correct": reading_order_correct,
            "table_detection_correct": table_detection_correct,
            "visual_label_correct": visual_label_correct,
            "overall_pass": overall_pass,
            "reviewer": reviewer,
            "annotator_b": annotator_b,
            "annotator_b_notes": annotator_b_notes,
            "adjudicated_overall": adjudicated_overall,
            "issue_flag": ISSUE_FLAGS.get(page["gold_page_id"], ""),
            "adjudication_note": adjudication_note,
            "notes": text_row.get("notes", "")[:500],
        })

    fields = [
        "gold_page_id",
        "document_id",
        "report_year",
        "page",
        "page_type",
        "text_complete",
        "numbers_correct",
        "reading_order_correct",
        "table_detection_correct",
        "visual_label_correct",
        "overall_pass",
        "reviewer",
        "annotator_b",
        "annotator_b_notes",
        "adjudicated_overall",
        "issue_flag",
        "adjudication_note",
        "notes",
    ]
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "rows": len(rows),
        "text_complete": dict(Counter(row["text_complete"] for row in rows)),
        "numbers_correct": dict(Counter(row["numbers_correct"] for row in rows)),
        "reading_order_correct": dict(Counter(row["reading_order_correct"] for row in rows)),
        "table_detection_correct": dict(Counter(row["table_detection_correct"] for row in rows)),
        "visual_label_correct": dict(Counter(row["visual_label_correct"] for row in rows)),
        "overall_pass": dict(Counter(row["overall_pass"] for row in rows)),
        "annotator_b": dict(Counter(row["annotator_b"] or "missing" for row in rows)),
        "adjudicated_overall": dict(Counter(row["adjudicated_overall"] for row in rows)),
        "issue_flags": dict(Counter(row["issue_flag"] or "none" for row in rows)),
        "reviewer": dict(Counter(row["reviewer"] for row in rows)),
    }
    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
