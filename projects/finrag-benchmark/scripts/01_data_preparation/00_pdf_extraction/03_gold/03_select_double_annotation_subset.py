"""Select a stratified 30-page subset for double annotation."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
GOLD_PAGES = PROJECT_ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "03_gold" / "gold_pages.csv"
OUT = PROJECT_ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "03_gold" / "double_annotation_pages.csv"
OUT_RESULTS = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "03_gold" / "double_annotation_pages.csv"
SUMMARY = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "03_gold" / "double_annotation_subset_summary.json"


TARGET_QUOTA = {
    "table_heavy": 5,
    "financial_statement": 5,
    "mixed_layout": 5,
    "figure_or_chart_candidate": 5,
    "numeric_heavy": 4,
    "text_heavy": 4,
    "notes_page": 1,
    "cross_reference": 1,
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def pick_spread(rows: list[dict[str, str]], quota: int) -> list[dict[str, str]]:
    if len(rows) <= quota:
        return rows[:]
    step = len(rows) / quota
    picked = []
    used = set()
    for index in range(quota):
        candidate = min(len(rows) - 1, int((index + 0.5) * step))
        while candidate in used and candidate + 1 < len(rows):
            candidate += 1
        used.add(candidate)
        picked.append(rows[candidate])
    return picked


def main() -> None:
    if not GOLD_PAGES.exists():
        raise FileNotFoundError(f"Run 01_select_gold_pages.py first: {GOLD_PAGES}")

    existing_annotators = {}
    if OUT.exists():
        for row in read_csv(OUT):
            existing_annotators[row.get("gold_page_id", "")] = {
                "annotator_a": row.get("annotator_a", ""),
                "annotator_b": row.get("annotator_b", ""),
            }

    rows = read_csv(GOLD_PAGES)
    by_type: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_type[row["page_type"]].append(row)

    selected = []
    for page_type, quota in TARGET_QUOTA.items():
        selected.extend(pick_spread(by_type.get(page_type, []), quota))

    if len(selected) < 30:
        seen = {(row["document_id"], row["page"]) for row in selected}
        for row in rows:
            key = (row["document_id"], row["page"])
            if key not in seen:
                selected.append(row)
                seen.add(key)
            if len(selected) >= 30:
                break

    selected = selected[:30]
    fields = ["gold_page_id", "document_id", "report_year", "page", "page_type", "annotator_a", "annotator_b"]
    output_rows = [
        {
            "gold_page_id": row["gold_page_id"],
            "document_id": row["document_id"],
            "report_year": row["report_year"],
            "page": row["page"],
            "page_type": row["page_type"],
            "annotator_a": existing_annotators.get(row["gold_page_id"], {}).get("annotator_a") or "YXJ",
            "annotator_b": existing_annotators.get(row["gold_page_id"], {}).get("annotator_b") or "LZH",
        }
        for row in selected
    ]

    write_csv(OUT, output_rows, fields)
    write_csv(OUT_RESULTS, output_rows, fields)

    actual_counts: dict[str, int] = defaultdict(int)
    for row in selected:
        actual_counts[row["page_type"]] += 1
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "rows": len(selected),
                "target_quota": TARGET_QUOTA,
                "actual_counts": dict(sorted(actual_counts.items())),
                "output_data": str(OUT),
                "output_results_copy": str(OUT_RESULTS),
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Wrote {len(selected)} stratified pages to {OUT}")


if __name__ == "__main__":
    main()
