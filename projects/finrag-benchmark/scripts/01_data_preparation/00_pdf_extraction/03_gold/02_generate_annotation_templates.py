"""Create CSV/JSONL templates for human gold annotation."""

from __future__ import annotations

import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
GOLD_PAGES = PROJECT_ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "03_gold" / "gold_pages.csv"
GOLD_DIR = PROJECT_ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "03_gold"


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    if not GOLD_PAGES.exists():
        raise FileNotFoundError(f"Run 01_select_gold_pages.py first: {GOLD_PAGES}")
    pages = read_csv(GOLD_PAGES)
    GOLD_DIR.mkdir(parents=True, exist_ok=True)

    write_jsonl(GOLD_DIR / "gold_text.jsonl", [{
        "gold_page_id": row["gold_page_id"],
        "document_id": row["document_id"],
        "page": int(row["page"]),
        "annotator_id": "",
        "gold_numeric_tokens": [],
        "gold_paragraphs": [],
        "notes": "",
    } for row in pages])

    write_jsonl(GOLD_DIR / "gold_layout.jsonl", [{
        "gold_page_id": row["gold_page_id"],
        "document_id": row["document_id"],
        "page": int(row["page"]),
        "annotator_id": "",
        "gold_blocks": [],
        "gold_reading_order": [],
        "notes": "",
    } for row in pages])

    write_jsonl(GOLD_DIR / "gold_tables.jsonl", [{
        "gold_page_id": row["gold_page_id"],
        "document_id": row["document_id"],
        "page": int(row["page"]),
        "annotator_id": "",
        "gold_tables": [],
        "notes": "",
    } for row in pages])

    with (GOLD_DIR / "gold_visual_labels.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["gold_page_id", "document_id", "page", "annotator_id", "visual_candidate", "visual_type", "notes"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in pages:
            writer.writerow({
                "gold_page_id": row["gold_page_id"],
                "document_id": row["document_id"],
                "page": row["page"],
                "annotator_id": "",
                "visual_candidate": "",
                "visual_type": "",
                "notes": "",
            })

    print(f"Wrote annotation templates to {GOLD_DIR}")


if __name__ == "__main__":
    main()



