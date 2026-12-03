"""Build cross-year extraction quality summary."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
AUDIT = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "01_audit" / "page_text_layer_audit.csv"
TABLES = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "02_extract" / "table_extraction_comparison.csv"
VISUAL = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "02_extract" / "multimodal_readiness.csv"
OUT = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "06_report" / "cross_year_extraction_quality.csv"


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    by_year = defaultdict(lambda: {
        "page_count": 0,
        "ocr_required_pages": 0,
        "table_candidates": 0,
        "visual_candidates": 0,
    })
    for row in read_csv(AUDIT):
        if not row.get("report_year") or not row.get("page"):
            continue
        item = by_year[row["report_year"]]
        item["page_count"] += 1
        if str(row.get("ocr_required", "")).lower() == "true":
            item["ocr_required_pages"] += 1

    for row in read_csv(TABLES):
        by_year[row["report_year"]]["table_candidates"] += 1

    for row in read_csv(VISUAL):
        if str(row.get("visual_candidate", "")).lower() == "true":
            by_year[row["report_year"]]["visual_candidates"] += 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = ["report_year", "page_count", "ocr_required_pages", "ocr_required_rate", "table_candidates", "visual_candidates"]
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for year in sorted(by_year):
            item = by_year[year]
            page_count = max(1, item["page_count"])
            writer.writerow({
                "report_year": year,
                "page_count": item["page_count"],
                "ocr_required_pages": item["ocr_required_pages"],
                "ocr_required_rate": round(item["ocr_required_pages"] / page_count, 4),
                "table_candidates": item["table_candidates"],
                "visual_candidates": item["visual_candidates"],
            })
    print(f"Wrote cross-year analysis to {OUT}")


if __name__ == "__main__":
    main()



