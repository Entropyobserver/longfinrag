"""Select a balanced 100-page gold extraction set."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
PAGES = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "01_audit" / "page_classification.csv"
OUT = PROJECT_ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "03_gold" / "gold_pages.csv"


TARGET_TYPES = [
    "text_heavy", "table_heavy", "financial_statement", "mixed_layout",
    "figure_or_chart_candidate", "numeric_heavy", "notes_page",
]


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    if not PAGES.exists():
        raise FileNotFoundError(f"Run 03_classify_pages.py first: {PAGES}")

    by_doc_type = defaultdict(list)
    for row in read_csv(PAGES):
        if row["page"]:
            by_doc_type[(row["document_id"], row["page_type"])].append(row)

    selected = []
    for (document_id, page_type), rows in sorted(by_doc_type.items()):
        if page_type in TARGET_TYPES and rows:
            selected.append(rows[len(rows) // 2])

    if len(selected) < 100:
        all_rows = [row for rows in by_doc_type.values() for row in rows]
        seen = {(row["document_id"], row["page"]) for row in selected}
        for row in all_rows:
            key = (row["document_id"], row["page"])
            if key not in seen:
                selected.append(row)
                seen.add(key)
            if len(selected) >= 100:
                break

    selected = selected[:100]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = ["gold_page_id", "document_id", "report_year", "page", "page_type", "annotation_status"]
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(selected, 1):
            writer.writerow({
                "gold_page_id": f"gold_p{index:03d}",
                "document_id": row["document_id"],
                "report_year": row["report_year"],
                "page": row["page"],
                "page_type": row["page_type"],
                "annotation_status": "todo",
            })
    print(f"Wrote {len(selected)} gold pages to {OUT}")


if __name__ == "__main__":
    main()



