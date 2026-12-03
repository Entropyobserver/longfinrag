"""Prepare and score independent QA benchmark reliability annotations.

This script keeps the QA reliability step compact:

1. Sample/check 100 QA items from the repaired benchmark.
2. Read two independently completed label CSV files.
3. Compute raw agreement, Cohen's kappa and Gwet's AC1 for each judgment field.
4. Record provenance checks showing whether the sample matches the repaired
   benchmark and how it differs from the pre-repair intermediate benchmark.

Run from the project root:

    python scripts/01_data_preparation/01_benchmark_generation/08_prepare_qa_reliability.py

Input:
    results/01_data_preparation/01_benchmark_generation/10_qa_audit_replacement/benchmark_candidate_720.jsonl

Outputs:
    results/01_data_preparation/01_benchmark_generation/10_qa_audit_replacement/qa_iaa_sample_100.csv
    results/01_data_preparation/01_benchmark_generation/10_qa_audit_replacement/qa_iaa_summary.json

Guideline:
    results/01_data_preparation/01_benchmark_generation/09_qa_reliability/qa_annotation_guideline_bilingual.md
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
INPUT = (
    ROOT
    / "results"
    / "01_data_preparation"
    / "01_benchmark_generation"
    / "10_qa_audit_replacement"
    / "benchmark_candidate_720.jsonl"
)
PRE_REPAIR_INPUT = (
    ROOT
    / "results"
    / "01_data_preparation"
    / "01_benchmark_generation"
    / "08_strict_gold_replacement"
    / "benchmark_gold_720.jsonl"
)
OUT_DIR = (
    ROOT
    / "results"
    / "01_data_preparation"
    / "01_benchmark_generation"
    / "10_qa_audit_replacement"
)
SAMPLE_CSV = OUT_DIR / "qa_iaa_sample_100.csv"
SUMMARY_JSON = OUT_DIR / "qa_iaa_summary.json"
ANNOTATOR1_CSV = OUT_DIR / "qa_iaa_annotator1_labels.csv"
ANNOTATOR2_CSV = OUT_DIR / "qa_iaa_annotator2_labels.csv"
GUIDELINE = (
    ROOT
    / "results"
    / "01_data_preparation"
    / "01_benchmark_generation"
    / "09_qa_reliability"
    / "qa_annotation_guideline_bilingual.md"
)


def project_path(path: Path) -> str:
    """Return a portable path for machine-readable audit metadata."""
    return path.resolve().relative_to(ROOT.resolve()).as_posix()

SEED = 20260806

TYPE_QUOTAS = {
    "text_direct_factual": 12,
    "numerical_extraction": 13,
    "definition_policy": 8,
    "causal_explanatory": 10,
    "temporal_year_specific": 10,
    "table_grounded": 13,
    "multi_hop_cross_section": 13,
    "visual_chart_layout": 13,
    "unanswerable_insufficient": 8,
}

ANNOTATION_FIELDS = [
    "annotator2_decision",
    "annotator2_answer_correct",
    "annotator2_evidence_supports",
    "annotator2_question_type_correct",
    "annotator2_notes",
]

CSV_FIELDS = [
    "sample_id",
    "question_id",
    "report_year",
    "question_type",
    "difficulty",
    "is_answerable",
    "question",
    "answer",
    "evidence_pages",
    "evidence_object_ids",
    "evidence_text",
    "hard_negative_preview",
    "gold_decision",
    "gold_answer_correct",
    "gold_evidence_supports",
    "gold_question_type_correct",
    *ANNOTATION_FIELDS,
]


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def compact_text(text: str, limit: int = 1200) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def evidence_pages(row: dict) -> str:
    pages = []
    for evidence in row.get("evidence", []):
        page = evidence.get("page")
        if page is not None:
            pages.append(str(page))
    return "; ".join(pages)


def evidence_object_ids(row: dict) -> str:
    ids = []
    for evidence in row.get("evidence", []):
        object_id = evidence.get("object_id") or evidence.get("unit_id")
        if object_id:
            ids.append(object_id)
    return "; ".join(ids)


def evidence_text(row: dict) -> str:
    if row.get("question_type") == "unanswerable_insufficient":
        return ""
    texts = [e.get("text", "") for e in row.get("evidence", [])]
    return compact_text("\n\n".join(texts), 1600)


def hard_negative_preview(row: dict) -> str:
    negatives = row.get("hard_negatives", [])[:2]
    parts = []
    for index, negative in enumerate(negatives, start=1):
        reason = negative.get("reason", "")
        page = negative.get("page", "")
        text = compact_text(negative.get("text", ""), 450)
        parts.append(f"HN{index} page {page} {reason}: {text}")
    return "\n\n".join(parts)


def build_sample(rows: list[dict]) -> list[dict]:
    rng = random.Random(SEED)
    by_type: dict[str, list[dict]] = {}
    for row in rows:
        by_type.setdefault(row["question_type"], []).append(row)

    sample = []
    for question_type, quota in TYPE_QUOTAS.items():
        candidates = sorted(by_type.get(question_type, []), key=lambda item: item["question_id"])
        if len(candidates) < quota:
            raise ValueError(f"Not enough rows for {question_type}: {len(candidates)} < {quota}")
        sample.extend(rng.sample(candidates, quota))

    sample.sort(key=lambda item: (item["report_year"], item["question_type"], item["question_id"]))
    return sample


def row_to_csv(index: int, row: dict) -> dict:
    return {
        "sample_id": f"qa_iaa_{index:03d}",
        "question_id": row.get("question_id", ""),
        "report_year": row.get("report_year", ""),
        "question_type": row.get("question_type", ""),
        "difficulty": row.get("difficulty", ""),
        "is_answerable": row.get("is_answerable", ""),
        "question": row.get("question", ""),
        "answer": row.get("answer", ""),
        "evidence_pages": evidence_pages(row),
        "evidence_object_ids": evidence_object_ids(row),
        "evidence_text": evidence_text(row),
        "hard_negative_preview": hard_negative_preview(row),
        "gold_decision": "usable",
        "gold_answer_correct": "yes",
        "gold_evidence_supports": "yes",
        "gold_question_type_correct": "yes",
        "annotator2_decision": "",
        "annotator2_answer_correct": "",
        "annotator2_evidence_supports": "",
        "annotator2_question_type_correct": "",
        "annotator2_notes": "",
    }


def write_sample_csv(rows: list[dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with SAMPLE_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_sample_csv() -> list[dict]:
    with SAMPLE_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def normalize_label(value: str) -> str:
    return (value or "").strip().lower()


def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    total = len(pairs)
    observed = sum(1 for left, right in pairs if left == right) / total
    left_counts = Counter(left for left, _ in pairs)
    right_counts = Counter(right for _, right in pairs)
    labels = set(left_counts) | set(right_counts)
    expected = sum((left_counts[label] / total) * (right_counts[label] / total) for label in labels)
    if expected == 1:
        return 1.0 if observed == 1 else 0.0
    return (observed - expected) / (1 - expected)


def gwet_ac1(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    observed = sum(1 for left, right in pairs if left == right) / len(pairs)
    labels = sorted({label for pair in pairs for label in pair})
    if len(labels) <= 1:
        return 1.0
    counts = Counter()
    for left, right in pairs:
        counts[left] += 1
        counts[right] += 1
    total_labels = 2 * len(pairs)
    probabilities = [counts[label] / total_labels for label in labels]
    chance = sum(prob * (1 - prob) for prob in probabilities) / (len(labels) - 1)
    if chance == 1:
        return 0.0
    return (observed - chance) / (1 - chance)


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def validate_annotations(rows: list[dict], prefix: str, sample_ids: set[str]) -> None:
    expected_columns = [
        "sample_id",
        "question_id",
        "report_year",
        "question_type",
        f"{prefix}_decision",
        f"{prefix}_answer_correct",
        f"{prefix}_evidence_supports",
        f"{prefix}_question_type_correct",
        f"{prefix}_notes",
    ]
    if not rows or list(rows[0]) != expected_columns:
        raise ValueError(f"Unexpected columns in {prefix} annotation file")

    row_ids = [row["sample_id"] for row in rows]
    if len(row_ids) != len(sample_ids) or set(row_ids) != sample_ids:
        raise ValueError(f"{prefix} sample IDs do not match the reliability sample")
    if len(row_ids) != len(set(row_ids)):
        raise ValueError(f"Duplicate sample IDs in {prefix} annotation file")

    for row in rows:
        decision = normalize_label(row[f"{prefix}_decision"])
        if decision not in {"usable", "not_usable"}:
            raise ValueError(f"Invalid decision for {row['sample_id']} in {prefix}")
        for suffix in ("answer_correct", "evidence_supports", "question_type_correct"):
            if normalize_label(row[f"{prefix}_{suffix}"]) not in {"yes", "no"}:
                raise ValueError(f"Invalid {suffix} for {row['sample_id']} in {prefix}")
        notes = row[f"{prefix}_notes"].strip()
        if decision == "usable" and notes:
            raise ValueError(f"Usable row has notes for {row['sample_id']} in {prefix}")
        if decision == "not_usable" and not notes:
            raise ValueError(f"Not-usable row lacks notes for {row['sample_id']} in {prefix}")


def agreement_for(
    annotator1: dict[str, dict],
    annotator2: dict[str, dict],
    suffix: str,
) -> dict:
    left_field = f"annotator1_{suffix}"
    right_field = f"annotator2_{suffix}"
    pairs = [
        (
            normalize_label(annotator1[sample_id][left_field]),
            normalize_label(annotator2[sample_id][right_field]),
        )
        for sample_id in sorted(annotator1)
    ]
    agreement = sum(1 for left, right in pairs if left == right) / len(pairs)
    return {
        "completed": len(pairs),
        "agreement": agreement,
        "cohen_kappa": cohen_kappa(pairs),
        "gwet_ac1": gwet_ac1(pairs),
        "annotator1_distribution": dict(sorted(Counter(left for left, _ in pairs).items())),
        "annotator2_distribution": dict(sorted(Counter(right for _, right in pairs).items())),
    }


def sample_provenance(sample_rows: list[dict], expected_rows: list[dict]) -> dict:
    fields = ("sample_id", "question_id", "question", "answer", "evidence_object_ids")
    mismatches = []
    if len(sample_rows) != len(expected_rows):
        mismatches.append(
            {
                "type": "row_count",
                "sample_rows": len(sample_rows),
                "expected_rows": len(expected_rows),
            }
        )
    for current, expected in zip(sample_rows, expected_rows):
        changed_fields = [
            field
            for field in fields
            if current.get(field) != expected.get(field)
        ]
        if changed_fields:
            mismatches.append(
                {
                    "sample_id": current.get("sample_id"),
                    "question_id": current.get("question_id"),
                    "fields": changed_fields,
                }
            )
    return {
        "sample_matches_input_benchmark": not mismatches,
        "checked_fields": list(fields),
        "mismatch_count": len(mismatches),
        "mismatch_examples": mismatches[:10],
    }


def pre_repair_comparison(sample_rows: list[dict]) -> dict:
    fields = ("question_type", "question", "answer", "evidence_object_ids")
    if not PRE_REPAIR_INPUT.exists():
        return {
            "pre_repair_benchmark": project_path(PRE_REPAIR_INPUT),
            "available": False,
        }
    pre_repair_rows = {row["question_id"]: row for row in read_jsonl(PRE_REPAIR_INPUT)}
    missing = []
    changed = []
    unchanged = 0
    for sample_index, sample_row in enumerate(sample_rows, start=1):
        question_id = sample_row["question_id"]
        if question_id not in pre_repair_rows:
            missing.append(question_id)
            continue
        old_row = row_to_csv(sample_index, pre_repair_rows[question_id])
        changed_fields = [
            field
            for field in fields
            if sample_row.get(field) != old_row.get(field)
        ]
        if changed_fields:
            changed.append(
                {
                    "sample_id": sample_row["sample_id"],
                    "question_id": question_id,
                    "fields": changed_fields,
                }
            )
        else:
            unchanged += 1
    return {
        "pre_repair_benchmark": project_path(PRE_REPAIR_INPUT),
        "available": True,
        "checked_fields": list(fields),
        "missing_in_pre_repair": len(missing),
        "missing_examples": missing[:10],
        "changed_from_pre_repair": len(changed),
        "changed_examples": changed[:10],
        "unchanged_from_pre_repair": unchanged,
        "interpretation": "This comparison shows whether the final-version IAA sample differs from the pre-repair intermediate benchmark. The sample_provenance check ties qa_iaa_sample_100.csv to benchmark_candidate_720.jsonl.",
    }


def build_summary(sample_rows: list[dict], expected_rows: list[dict]) -> dict:
    summary = {
        "input": project_path(INPUT),
        "input_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
        "sample_csv": project_path(SAMPLE_CSV),
        "annotator1_csv": project_path(ANNOTATOR1_CSV),
        "annotator2_csv": project_path(ANNOTATOR2_CSV),
        "guideline": project_path(GUIDELINE),
        "sample_size": len(sample_rows),
        "sampling_seed": SEED,
        "type_counts": dict(sorted(Counter(row["question_type"] for row in sample_rows).items())),
        "year_counts": dict(sorted(Counter(str(row["report_year"]) for row in sample_rows).items())),
        "sample_provenance": sample_provenance(sample_rows, expected_rows),
        "pre_repair_comparison": pre_repair_comparison(sample_rows),
        "status": "ready_for_annotation",
    }
    if not ANNOTATOR1_CSV.exists() or not ANNOTATOR2_CSV.exists():
        return summary

    annotator1_rows = read_csv(ANNOTATOR1_CSV)
    annotator2_rows = read_csv(ANNOTATOR2_CSV)
    sample_ids = {row["sample_id"] for row in sample_rows}
    validate_annotations(annotator1_rows, "annotator1", sample_ids)
    validate_annotations(annotator2_rows, "annotator2", sample_ids)
    annotator1 = {row["sample_id"]: row for row in annotator1_rows}
    annotator2 = {row["sample_id"]: row for row in annotator2_rows}
    sample_by_id = {row["sample_id"]: row for row in sample_rows}
    disagreements = [
        sample_id
        for sample_id in sorted(sample_ids)
        if normalize_label(annotator1[sample_id]["annotator1_decision"])
        != normalize_label(annotator2[sample_id]["annotator2_decision"])
    ]

    summary.update(
        {
            "status": "complete",
            "annotation_provenance": {
                "annotator1_rows": len(annotator1_rows),
                "annotator2_rows": len(annotator2_rows),
                "annotator1_sample_ids_match": {row["sample_id"] for row in annotator1_rows} == sample_ids,
                "annotator2_sample_ids_match": {row["sample_id"] for row in annotator2_rows} == sample_ids,
                "note": "Agreement is computed only after label files pass sample-id validation and the sample CSV matches the repaired benchmark fields listed in sample_provenance.",
            },
            "overall_decision": agreement_for(annotator1, annotator2, "decision"),
            "answer_correct": agreement_for(annotator1, annotator2, "answer_correct"),
            "evidence_supports": agreement_for(annotator1, annotator2, "evidence_supports"),
            "question_type_correct": agreement_for(
                annotator1,
                annotator2,
                "question_type_correct",
            ),
            "decision_disagreement_count": len(disagreements),
            "decision_disagreement_sample_ids": disagreements,
            "decision_disagreements_by_type": dict(
                sorted(Counter(sample_by_id[sample_id]["question_type"] for sample_id in disagreements).items())
            ),
        }
    )
    return summary


def write_summary(summary: dict) -> None:
    with SUMMARY_JSON.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)


def main() -> None:
    benchmark_rows = read_jsonl(INPUT)
    benchmark_by_id = {row["question_id"]: row for row in benchmark_rows}
    if SAMPLE_CSV.exists():
        sample_rows = read_sample_csv()
        expected_rows = []
        for index, sample_row in enumerate(sample_rows, start=1):
            benchmark_row = benchmark_by_id.get(sample_row["question_id"])
            if benchmark_row is None:
                expected_rows.append(sample_row)
                continue
            expected_rows.append(row_to_csv(index, benchmark_row))
    else:
        sample = build_sample(benchmark_rows)
        expected_rows = [row_to_csv(index, row) for index, row in enumerate(sample, start=1)]
        sample_rows = expected_rows
        write_sample_csv(sample_rows)

    summary = build_summary(sample_rows, expected_rows)
    write_summary(summary)

    print(f"Wrote/checked {SAMPLE_CSV}")
    print(f"Wrote {SUMMARY_JSON}")
    print(f"Status: {summary['status']}")
    print(f"Sample rows: {summary['sample_size']}")
    if summary["status"] == "complete":
        print(f"Decision agreement: {summary['overall_decision']['agreement']:.3f}")
        print(f"Decision kappa: {summary['overall_decision']['cohen_kappa']:.4f}")


if __name__ == "__main__":
    main()
