#!/usr/bin/env python3
"""Cross-model retrieval failure summary.

This script compares failure categories across selected retrieval methods using
existing top-k outputs. It does not generate manual review samples.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = PROJECT_ROOT / "results" / "02_eval_corpus"
OUTPUT_DIR = PROJECT_ROOT / "results" / "09_error_analysis"

METHOD_FILES = {
    "BM25": PROJECT_ROOT / "results" / "04_bm25" / "bm25_topk.jsonl",
    "BM25-year": PROJECT_ROOT / "results" / "04_bm25" / "bm25_year_topk.jsonl",
    "BGE-M3-year": PROJECT_ROOT / "results" / "05_dense" / "BAAI__bge-m3_year_topk.jsonl",
    "E5-year": PROJECT_ROOT / "results" / "05_dense" / "intfloat__e5-large-v2_year_topk.jsonl",
    "Hybrid BM25+BGE": PROJECT_ROOT
    / "results"
    / "06_hybrid"
    / "hybrid_rrf_bm25_year__BAAI__bge-m3_year_topk.jsonl",
    "Hybrid BM25+E5": PROJECT_ROOT
    / "results"
    / "06_hybrid"
    / "hybrid_rrf_bm25_year__intfloat__e5-large-v2_year_topk.jsonl",
}

FAILURE_ORDER = [
    "object_hit",
    "same_page_wrong_object",
    "adjacent_page_same_document",
    "same_document_wrong_page",
    "wrong_document_or_year",
    "no_retrieval_result",
]


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def classify_failure(question: dict, retrieval: dict) -> str:
    gold_ids = set(question["gold_evidence_object_ids"])
    gold_pages = {page for page in question.get("gold_evidence_pages", []) if page is not None}
    gold_doc = question.get("document_id")
    top_k = retrieval.get("top_k", [])

    retrieved_ids = {item.get("object_id") for item in top_k}
    same_doc_items = [item for item in top_k if item.get("document_id") == gold_doc]
    same_doc_pages = {item.get("page") for item in same_doc_items if item.get("page") is not None}
    all_docs = {item.get("document_id") for item in top_k}

    object_hit = bool(gold_ids & retrieved_ids)
    page_hit = bool(gold_pages & same_doc_pages)
    adjacent_hit = any(abs(int(page) - int(gold_page)) <= 1 for page in same_doc_pages for gold_page in gold_pages)
    same_doc_hit = bool(same_doc_items)
    wrong_document_only = bool(top_k) and gold_doc not in all_docs

    if object_hit:
        return "object_hit"
    if page_hit:
        return "same_page_wrong_object"
    if adjacent_hit:
        return "adjacent_page_same_document"
    if same_doc_hit:
        return "same_document_wrong_page"
    if wrong_document_only:
        return "wrong_document_or_year"
    return "no_retrieval_result"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    questions = {
        row["question_id"]: row
        for row in load_jsonl(CORPUS_DIR / "eval_questions.jsonl")
        if row["is_answerable"] and row["gold_evidence_object_ids"]
    }

    rows: list[dict] = []
    long_rows: list[dict] = []
    question_rows: list[dict] = []
    for method, path in METHOD_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing top-k file for {method}: {path}")
        retrieval_rows = load_jsonl(path)
        counter: Counter[str] = Counter()
        analyzed = 0
        for retrieval in retrieval_rows:
            question = questions.get(retrieval["question_id"])
            if not question:
                continue
            failure_type = classify_failure(question, retrieval)
            counter[failure_type] += 1
            analyzed += 1
            question_rows.append(
                {
                    "method": method,
                    "question_id": retrieval["question_id"],
                    "question": question.get("question", ""),
                    "question_type": question.get("question_type", ""),
                    "document_id": question.get("document_id"),
                    "gold_evidence_pages": question.get("gold_evidence_pages", []),
                    "gold_evidence_object_ids": question.get("gold_evidence_object_ids", []),
                    "failure_type": failure_type,
                    "top_k": [
                        {
                            "rank": item.get("rank"),
                            "object_id": item.get("object_id"),
                            "document_id": item.get("document_id"),
                            "page": item.get("page"),
                            "object_type": item.get("object_type"),
                        }
                        for item in retrieval.get("top_k", [])
                    ],
                }
            )

        row = {
            "method": method,
            "n": analyzed,
        }
        for failure_type in FAILURE_ORDER:
            count = counter.get(failure_type, 0)
            rate = count / analyzed if analyzed else 0.0
            row[f"{failure_type}_count"] = count
            row[f"{failure_type}_rate"] = round(rate, 6)
            long_rows.append(
                {
                    "method": method,
                    "failure_type": failure_type,
                    "count": count,
                    "rate": round(rate, 6),
                }
            )
        rows.append(row)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT_DIR / "cross_model_failure_summary.csv", rows)
    write_csv(OUTPUT_DIR / "cross_model_failure_summary_long.csv", long_rows)
    write_jsonl(OUTPUT_DIR / "cross_model_failure_by_question.jsonl", question_rows)
    with (OUTPUT_DIR / "cross_model_failure_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "method_files": {name: str(path.relative_to(PROJECT_ROOT)) for name, path in METHOD_FILES.items()},
                "failure_order": FAILURE_ORDER,
                "rows": rows,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print(
        json.dumps(
            {
                "output_csv": str((OUTPUT_DIR / "cross_model_failure_summary.csv").relative_to(PROJECT_ROOT)),
                "output_long_csv": str((OUTPUT_DIR / "cross_model_failure_summary_long.csv").relative_to(PROJECT_ROOT)),
                "output_json": str((OUTPUT_DIR / "cross_model_failure_summary.json").relative_to(PROJECT_ROOT)),
                "output_by_question": str(
                    (OUTPUT_DIR / "cross_model_failure_by_question.jsonl").relative_to(PROJECT_ROOT)
                ),
                "methods": len(rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
