"""Extract simple table candidates from layout blocks."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
BLOCKS = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "02_extract" / "layout_blocks.jsonl"
OUT = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "02_extract" / "table_extraction_comparison.csv"


def classify_complexity(text: str) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    numbers = len(re.findall(r"(?<!\w)-?\d[\d,.\s]*%?", text))
    if len(lines) <= 4 and numbers <= 12:
        return "simple_single_header"
    if numbers <= 40:
        return "medium_multi_row_header"
    if any(word in text.lower() for word in ["footnote", "note ", "total", "subtotal"]):
        return "hard_footnotes_or_nested_structure"
    return "hard_merged_cells"


def as_int(value) -> int:
    try:
        return int(value)
    except Exception:
        return 0


def main() -> None:
    if not BLOCKS.exists():
        raise FileNotFoundError(f"Run 02_extract_layout_blocks.py first: {BLOCKS}")
    records = [json.loads(line) for line in BLOCKS.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for record in records:
        if record["object_type"] != "table_candidate":
            continue
        text = record["text"]
        numeric_count = as_int(record.get("numeric_token_count")) or len(re.findall(r"(?<!\w)-?\d[\d,.\s]*%?", text))
        line_count = as_int(record.get("line_count")) or max(1, len([line for line in text.splitlines() if line.strip()]))
        rows.append({
            "object_id": record["object_id"],
            "document_id": record["document_id"],
            "report_year": record["report_year"],
            "page": record["page"],
            "table_detected": True,
            "numeric_cell_count": numeric_count,
            "row_count_proxy": line_count,
            "column_count_proxy": "",
            "table_complexity": classify_complexity(text),
            "manual_valid": "",
            "source_tool": record["source_tool"],
        })

    fields = [
        "object_id", "document_id", "report_year", "page", "table_detected",
        "numeric_cell_count", "row_count_proxy", "column_count_proxy",
        "table_complexity", "manual_valid", "source_tool",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} table candidates to {OUT}")


if __name__ == "__main__":
    main()



