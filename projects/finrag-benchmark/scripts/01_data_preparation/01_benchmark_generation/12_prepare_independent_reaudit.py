#!/usr/bin/env python3
"""Create a fresh, non-overlapping benchmark re-audit sample and review form."""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULT_ROOT = PROJECT_ROOT / "results" / "01_data_preparation" / "01_benchmark_generation"
BENCHMARK = RESULT_ROOT / "10_qa_audit_replacement" / "benchmark_candidate_720.jsonl"
ORIGINAL_SAMPLE = RESULT_ROOT / "10_qa_audit_replacement" / "qa_iaa_sample_100.csv"
OUTPUT_DIR = RESULT_ROOT / "11_independent_reaudit"
SEED = 20260928
SAMPLE_SIZE = 100


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def allocate(groups: dict[str, list[dict]], total: int) -> dict[str, int]:
    sizes = {key: len(value) for key, value in groups.items()}
    raw = {key: total * size / sum(sizes.values()) for key, size in sizes.items()}
    counts = {key: int(value) for key, value in raw.items()}
    for key in sorted(raw, key=lambda item: (raw[item] - counts[item], item), reverse=True):
        if sum(counts.values()) >= total:
            break
        counts[key] += 1
    return counts


def main() -> None:
    with ORIGINAL_SAMPLE.open("r", encoding="utf-8-sig", newline="") as handle:
        original_ids = {row["question_id"] for row in csv.DictReader(handle)}

    candidates = [row for row in load_jsonl(BENCHMARK) if row["question_id"] not in original_ids]
    groups = defaultdict(list)
    for row in candidates:
        groups[row["question_type"]].append(row)

    rng = random.Random(SEED)
    counts = allocate(groups, SAMPLE_SIZE)
    selected = []
    for question_type in sorted(groups):
        group = sorted(groups[question_type], key=lambda row: (row["report_year"], row["question_id"]))
        rng.shuffle(group)
        selected.extend(group[: counts[question_type]])
    rng.shuffle(selected)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    review_path = OUTPUT_DIR / "independent_reaudit_100_review.csv"
    key_path = OUTPUT_DIR / "independent_reaudit_100_key.csv"
    summary_path = OUTPUT_DIR / "independent_reaudit_100_summary.json"

    review_fields = [
        "sample_id", "report_year", "question_type", "is_answerable", "question", "answer",
        "evidence_pages", "evidence_object_ids", "evidence_text", "decision",
        "answer_correct", "evidence_supports", "question_type_correct", "notes",
    ]
    key_fields = ["sample_id", "question_id"]
    with review_path.open("w", encoding="utf-8-sig", newline="") as review_handle, key_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as key_handle:
        review_writer = csv.DictWriter(review_handle, fieldnames=review_fields)
        key_writer = csv.DictWriter(key_handle, fieldnames=key_fields)
        review_writer.writeheader()
        key_writer.writeheader()
        for index, row in enumerate(selected, start=1):
            sample_id = f"reaudit_{index:03d}"
            evidence = row.get("evidence", [])
            review_writer.writerow({
                "sample_id": sample_id,
                "report_year": row.get("report_year"),
                "question_type": row.get("question_type"),
                "is_answerable": row.get("is_answerable"),
                "question": row.get("question"),
                "answer": row.get("answer"),
                "evidence_pages": " | ".join(str(item.get("page", "")) for item in evidence),
                "evidence_object_ids": " | ".join(
                    str(item.get("object_id") or item.get("unit_id") or "") for item in evidence
                ),
                "evidence_text": "\n\n---\n\n".join(str(item.get("text", "")) for item in evidence),
                "decision": "",
                "answer_correct": "",
                "evidence_supports": "",
                "question_type_correct": "",
                "notes": "",
            })
            key_writer.writerow({"sample_id": sample_id, "question_id": row["question_id"]})

    summary = {
        "status": "awaiting_independent_human_review",
        "sample_size": len(selected),
        "seed": SEED,
        "excluded_original_audit_items": len(original_ids),
        "overlap_with_original_audit": len({row["question_id"] for row in selected} & original_ids),
        "question_type_counts": dict(sorted(Counter(row["question_type"] for row in selected).items())),
        "report_year_counts": dict(sorted(Counter(str(row["report_year"]) for row in selected).items())),
        "review_file": str(review_path.relative_to(PROJECT_ROOT)),
        "key_file": str(key_path.relative_to(PROJECT_ROOT)),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
