"""Detect pages that may need visual or multimodal processing."""

from __future__ import annotations

import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
PAGES = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "01_audit" / "page_classification.csv"
OUT = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "02_extract" / "multimodal_readiness.csv"


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_float(value: str) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def as_int(value: str) -> int:
    try:
        return int(float(value))
    except Exception:
        return 0


def score(row: dict) -> float:
    value = 0.0
    value += min(0.5, as_float(row["image_area_ratio"]))
    value += min(0.3, as_int(row["image_count"]) * 0.06)
    if row["page_type"] == "figure_or_chart_candidate":
        value += 0.25
    if row["page_type"] == "mixed_layout":
        value += 0.10
    return round(min(1.0, value), 4)


def main() -> None:
    if not PAGES.exists():
        raise FileNotFoundError(f"Run 03_classify_pages.py first: {PAGES}")
    rows = []
    for row in read_csv(PAGES):
        visual_score = score(row)
        rows.append({
            "document_id": row["document_id"],
            "report_year": row["report_year"],
            "page": row["page"],
            "page_type": row["page_type"],
            "image_count": row["image_count"],
            "image_area_ratio": row["image_area_ratio"],
            "visual_candidate": visual_score >= 0.25,
            "visual_score": visual_score,
        })

    fields = ["document_id", "report_year", "page", "page_type", "image_count", "image_area_ratio", "visual_candidate", "visual_score"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()



