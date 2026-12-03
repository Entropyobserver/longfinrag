"""Compute reliability for the PDF extraction quality audit.

Preferred input:
  data/.../03_gold/gold_annotations_p001_p100.csv

This file contains the second reviewer's 100-page approve/reject labels. The
script compares those labels against page-level quality judgments derived from
the audit (`gold_page_quality_judgments.csv`).

Fallback:
  data/.../03_gold/double_annotation_pages.csv

If the 100-page file is absent, the script computes agreement from the 30-page
double-annotation subset when both annotator columns are filled.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
GOLD_DIR = PROJECT_ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "03_gold"
RESULT_DIR = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "03_gold"

FULL_B = GOLD_DIR / "gold_annotations_p001_p100.csv"
QUALITY = RESULT_DIR / "gold_page_quality_judgments.csv"
DOUBLE = GOLD_DIR / "double_annotation_pages.csv"
OUT = RESULT_DIR / "annotation_reliability.csv"
OUT_JSON = RESULT_DIR / "annotation_reliability.json"
DISAGREEMENTS = RESULT_DIR / "annotation_disagreements.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def normalize_label(value: str) -> str:
    return value.strip().lower()


def cohen_kappa(labels_a: list[str], labels_b: list[str]) -> float | None:
    if not labels_a or len(labels_a) != len(labels_b):
        return None
    n = len(labels_a)
    observed = sum(a == b for a, b in zip(labels_a, labels_b)) / n
    label_set = sorted(set(labels_a) | set(labels_b))
    expected = 0.0
    for label in label_set:
        pa = sum(a == label for a in labels_a) / n
        pb = sum(b == label for b in labels_b) / n
        expected += pa * pb
    if expected == 1.0:
        return 1.0 if observed == 1.0 else None
    return (observed - expected) / (1.0 - expected)


def labels_from_full_review() -> tuple[str, list[dict[str, str]], list[tuple[str, str, dict[str, str]]]]:
    quality_rows = read_csv(QUALITY)
    annotator_b_rows = read_csv(FULL_B)
    quality_by_id = {
        row["gold_page_id"]: "approve" if row.get("overall_pass") == "pass" else "reject"
        for row in quality_rows
    }
    pairs = []
    merged_rows = []
    for row in annotator_b_rows:
        gold_id = row["gold_page_id"]
        annotator_a = quality_by_id.get(gold_id, "")
        annotator_b = normalize_label(row.get("annotator_b", ""))
        if annotator_a and annotator_b:
            merged = dict(row)
            merged["annotator_a"] = annotator_a
            pairs.append((annotator_a, annotator_b, merged))
            merged_rows.append(merged)
    return "gold_annotations_p001_p100.csv", merged_rows, pairs


def labels_from_double_subset() -> tuple[str, list[dict[str, str]], list[tuple[str, str, dict[str, str]]]]:
    rows = read_csv(DOUBLE)
    pairs = []
    for row in rows:
        annotator_a = normalize_label(row.get("annotator_a", ""))
        annotator_b = normalize_label(row.get("annotator_b", ""))
        if annotator_a and annotator_b:
            pairs.append((annotator_a, annotator_b, row))
    return "double_annotation_pages.csv", rows, pairs


def main() -> None:
    source, rows, pairs = labels_from_full_review() if FULL_B.exists() else labels_from_double_subset()

    labels_a = [a for a, _, _ in pairs]
    labels_b = [b for _, b, _ in pairs]
    agreement = None
    kappa = None
    if pairs:
        agreement = sum(a == b for a, b, _ in pairs) / len(pairs)
        kappa = cohen_kappa(labels_a, labels_b)

    confusion = Counter((a, b) for a, b, _ in pairs)
    disagreements = [row for a, b, row in pairs if a != b]
    report = {
        "status": "complete" if pairs else "pending",
        "source_file": source,
        "rows_in_source": len(rows),
        "completed_double_annotations": len(pairs),
        "agreement": agreement,
        "cohen_kappa": kappa,
        "label_counts_annotator_a": dict(Counter(labels_a)),
        "label_counts_annotator_b": dict(Counter(labels_b)),
        "confusion": {f"{a}->{b}": count for (a, b), count in sorted(confusion.items())},
        "disagreements": len(disagreements),
    }

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["metric", "value", "notes"])
        writer.writeheader()
        writer.writerow({"metric": "status", "value": report["status"], "notes": ""})
        writer.writerow({"metric": "source_file", "value": source, "notes": ""})
        writer.writerow({"metric": "rows_in_source", "value": len(rows), "notes": ""})
        writer.writerow({"metric": "completed_double_annotations", "value": len(pairs), "notes": ""})
        writer.writerow({
            "metric": "agreement",
            "value": "" if agreement is None else f"{agreement:.4f}",
            "notes": "Binary approve/reject agreement.",
        })
        writer.writerow({
            "metric": "cohen_kappa",
            "value": "" if kappa is None else f"{kappa:.4f}",
            "notes": "Chance-corrected binary approve/reject agreement.",
        })
        writer.writerow({"metric": "disagreements", "value": len(disagreements), "notes": ""})

    with OUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    if disagreements:
        fields = []
        for row in disagreements:
            for field in row.keys():
                if field is not None and field not in fields:
                    fields.append(field)
        with DISAGREEMENTS.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in disagreements:
                cleaned = {field: row.get(field, "") for field in fields}
                if None in row:
                    cleaned["annotator_b_notes"] = " ".join([cleaned.get("annotator_b_notes", ""), " ".join(row[None])]).strip()
                writer.writerow(cleaned)
    elif DISAGREEMENTS.exists():
        DISAGREEMENTS.unlink()

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
