#!/usr/bin/env python3
"""Analyze retrieval failures for the gold benchmark pipeline."""

from __future__ import annotations

import csv
import json
import argparse
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = PROJECT_ROOT / "results" / "02_eval_corpus"
RETRIEVAL_DIR = PROJECT_ROOT / "results" / "04_bm25"
OUTPUT_DIR = PROJECT_ROOT / "results" / "09_error_analysis"
DEFAULT_RETRIEVAL_FILE = RETRIEVAL_DIR / "bm25_topk.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def classify_failure(question: dict, retrieval: dict) -> tuple[str, dict]:
    gold_ids = set(question["gold_evidence_object_ids"])
    gold_pages = {page for page in question.get("gold_evidence_pages", []) if page is not None}
    gold_doc = question.get("document_id")
    top_k = retrieval.get("top_k", [])

    retrieved_ids = {item.get("object_id") for item in top_k}
    same_doc_items = [item for item in top_k if item.get("document_id") == gold_doc]
    same_doc_pages = {item.get("page") for item in same_doc_items if item.get("page") is not None}
    all_pages = {item.get("page") for item in top_k if item.get("page") is not None}
    all_docs = {item.get("document_id") for item in top_k}

    object_hit = bool(gold_ids & retrieved_ids)
    page_hit = bool(gold_pages & same_doc_pages)
    adjacent_hit = any(abs(int(page) - int(gold_page)) <= 1 for page in same_doc_pages for gold_page in gold_pages)
    same_doc_hit = bool(same_doc_items)
    wrong_document_only = bool(top_k) and gold_doc not in all_docs

    detail = {
        "object_hit": object_hit,
        "page_hit": page_hit,
        "adjacent_page_hit": adjacent_hit,
        "same_document_hit": same_doc_hit,
        "wrong_document_only": wrong_document_only,
        "gold_pages": sorted(gold_pages),
        "top_pages_same_document": sorted(same_doc_pages),
        "top_pages_all": sorted(page for page in all_pages if page is not None)[:20],
        "top_documents": sorted(doc for doc in all_docs if doc)[:10],
    }

    if object_hit:
        return "object_hit", detail
    if page_hit:
        return "same_page_wrong_object", detail
    if adjacent_hit:
        return "adjacent_page_same_document", detail
    if same_doc_hit:
        return "same_document_wrong_page", detail
    if wrong_document_only:
        return "wrong_document_or_year", detail
    return "no_retrieval_result", detail


def compact_topk(top_k: list[dict], limit: int = 5) -> list[dict]:
    compact = []
    for item in top_k[:limit]:
        compact.append(
            {
                "rank": item.get("rank"),
                "object_id": clean_value(item.get("object_id")),
                "document_id": clean_value(item.get("document_id")),
                "page": clean_value(item.get("page")),
                "object_type": clean_value(item.get("object_type")),
                "page_type": clean_value(item.get("page_type")),
                "score": item.get("score"),
                "text_preview": (item.get("text") or "")[:350],
            }
        )
    return compact


def clean_value(value):
    if value is None:
        return None
    if isinstance(value, (int, float, str, bool)):
        if isinstance(value, float) and value != value:
            return None
        return value
    return str(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-file", type=Path, default=DEFAULT_RETRIEVAL_FILE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    retrieval_file = args.retrieval_file.resolve()
    method = retrieval_file.stem.replace("_topk", "")
    questions = {
        row["question_id"]: row
        for row in load_jsonl(CORPUS_DIR / "eval_questions.jsonl")
        if row["is_answerable"] and row["gold_evidence_object_ids"]
    }
    retrieval_rows = load_jsonl(retrieval_file)

    analyzed = []
    for retrieval in retrieval_rows:
        question = questions.get(retrieval["question_id"])
        if not question:
            continue
        failure_type, detail = classify_failure(question, retrieval)
        row = {
            "question_id": question["question_id"],
            "question_type": question["question_type"],
            "document_id": question["document_id"],
            "report_year": question["report_year"],
            "question": question["question"],
            "answer": question["answer"],
            "gold_evidence_object_ids": question["gold_evidence_object_ids"],
            "gold_evidence_pages": question["gold_evidence_pages"],
            "failure_type": failure_type,
            "detail": detail,
            "top_k": compact_topk(retrieval.get("top_k", []), limit=10),
        }
        analyzed.append(row)

    failures = [row for row in analyzed if row["failure_type"] != "object_hit"]
    type_counts = Counter(row["failure_type"] for row in analyzed)
    by_question_type = defaultdict(Counter)
    for row in analyzed:
        by_question_type[row["question_type"]][row["failure_type"]] += 1

    summary_rows = [
        {
            "failure_type": key,
            "count": value,
            "rate": value / len(analyzed) if analyzed else 0.0,
        }
        for key, value in sorted(type_counts.items())
    ]
    by_type_rows = []
    for question_type, counter in sorted(by_question_type.items()):
        total = sum(counter.values())
        for failure_type, count in sorted(counter.items()):
            by_type_rows.append(
                {
                    "question_type": question_type,
                    "failure_type": failure_type,
                    "count": count,
                    "rate_within_type": count / total if total else 0.0,
                }
            )

    # Deterministic stratified sample for manual inspection.
    sample = []
    per_type_counter = defaultdict(int)
    for row in failures:
        key = row["failure_type"]
        if per_type_counter[key] < 8:
            sample.append(row)
            per_type_counter[key] += 1
        if len(sample) >= 30:
            break

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUTPUT_DIR / f"{method}_failure_analysis.jsonl", analyzed)
    write_jsonl(OUTPUT_DIR / f"{method}_failure_sample_30.jsonl", sample)
    review_rows = []
    for row in sample:
        top1 = row["top_k"][0] if row["top_k"] else {}
        top2 = row["top_k"][1] if len(row["top_k"]) > 1 else {}
        top3 = row["top_k"][2] if len(row["top_k"]) > 2 else {}
        review_rows.append(
            {
                "question_id": row["question_id"],
                "question_type": row["question_type"],
                "auto_failure_type": row["failure_type"],
                "question": row["question"],
                "gold_pages": ";".join(str(page) for page in row["gold_evidence_pages"]),
                "answer": row["answer"],
                "top1_page": top1.get("page"),
                "top1_object_id": top1.get("object_id"),
                "top1_text": top1.get("text_preview"),
                "top2_page": top2.get("page"),
                "top2_text": top2.get("text_preview"),
                "top3_page": top3.get("page"),
                "top3_text": top3.get("text_preview"),
                "manual_judgment": "",
                "manual_notes": "",
            }
        )
    write_csv(OUTPUT_DIR / f"{method}_failure_sample_30_review.csv", review_rows)
    write_csv(OUTPUT_DIR / f"{method}_failure_summary.csv", summary_rows)
    write_csv(OUTPUT_DIR / f"{method}_failure_by_question_type.csv", by_type_rows)

    summary = {
        "method": method,
        "retrieval_file": str(retrieval_file.relative_to(PROJECT_ROOT)),
        "questions_analyzed": len(analyzed),
        "object_hits": type_counts.get("object_hit", 0),
        "object_misses": len(failures),
        "failure_type_counts": dict(sorted(type_counts.items())),
        "outputs": {
            "analysis": str((OUTPUT_DIR / f"{method}_failure_analysis.jsonl").relative_to(PROJECT_ROOT)),
            "sample": str((OUTPUT_DIR / f"{method}_failure_sample_30.jsonl").relative_to(PROJECT_ROOT)),
            "sample_review_csv": str((OUTPUT_DIR / f"{method}_failure_sample_30_review.csv").relative_to(PROJECT_ROOT)),
            "summary_csv": str((OUTPUT_DIR / f"{method}_failure_summary.csv").relative_to(PROJECT_ROOT)),
            "by_type_csv": str((OUTPUT_DIR / f"{method}_failure_by_question_type.csv").relative_to(PROJECT_ROOT)),
        },
    }
    (OUTPUT_DIR / f"{method}_failure_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
