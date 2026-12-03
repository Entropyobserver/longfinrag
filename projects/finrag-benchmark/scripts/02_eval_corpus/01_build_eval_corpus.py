#!/usr/bin/env python3
"""Build normalized evaluation corpus and question files."""

from __future__ import annotations

import json
import argparse
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK_FILE = (
    PROJECT_ROOT
    / "results"
    / "01_data_preparation"
    / "01_benchmark_generation"
    / "10_qa_audit_replacement"
    / "benchmark_candidate_720.jsonl"
)
RAG_UNITS_FILE = PROJECT_ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "05_indexing" / "rag_units.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "results" / "02_eval_corpus"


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


def normalize_corpus_unit(row: dict) -> dict:
    object_id = row.get("object_id") or row.get("source_object_id") or row.get("unit_id")
    text = row.get("retrieval_text") or row.get("text") or ""
    metadata = row.get("metadata") or {}
    return {
        "object_id": object_id,
        "unit_id": row.get("unit_id") or object_id,
        "document_id": row.get("document_id"),
        "report_year": row.get("report_year") or row.get("year"),
        "page": row.get("page"),
        "object_type": row.get("object_type"),
        "page_type": row.get("page_type") or metadata.get("page_type"),
        "text": text.strip(),
    }


def normalize_question(row: dict) -> dict:
    evidence = row.get("evidence") or []
    gold_ids = [item.get("object_id") or item.get("unit_id") for item in evidence if item.get("object_id") or item.get("unit_id")]
    gold_pages = [item.get("page") for item in evidence if item.get("page") is not None]
    return {
        "question_id": row.get("question_id"),
        "document_id": row.get("document_id"),
        "report_year": row.get("report_year"),
        "question_type": row.get("question_type"),
        "difficulty": row.get("difficulty"),
        "is_answerable": row.get("is_answerable", bool(gold_ids)),
        "question": row.get("question"),
        "answer": row.get("answer"),
        "gold_evidence_object_ids": gold_ids,
        "gold_evidence_pages": gold_pages,
        "gold_evidence_count": len(gold_ids),
        "evidence_modality": row.get("evidence_modality"),
        "evidence_scope": row.get("evidence_scope"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-file", type=Path, default=DEFAULT_BENCHMARK_FILE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    benchmark_file = args.benchmark_file.resolve()
    if not benchmark_file.exists():
        raise FileNotFoundError(benchmark_file)
    if not RAG_UNITS_FILE.exists():
        raise FileNotFoundError(RAG_UNITS_FILE)

    corpus = [normalize_corpus_unit(row) for row in load_jsonl(RAG_UNITS_FILE)]
    corpus = [row for row in corpus if row["object_id"] and row["text"]]

    questions = [normalize_question(row) for row in load_jsonl(benchmark_file)]

    corpus_ids = {row["object_id"] for row in corpus}
    answerable_questions = [row for row in questions if row["is_answerable"]]
    missing_gold_ids = sorted(
        {
            gold_id
            for row in answerable_questions
            for gold_id in row["gold_evidence_object_ids"]
            if gold_id not in corpus_ids
        }
    )

    summary = {
        "benchmark_file": str(benchmark_file.relative_to(PROJECT_ROOT)),
        "rag_units_file": str(RAG_UNITS_FILE.relative_to(PROJECT_ROOT.parents[1])),
        "corpus_units": len(corpus),
        "questions": len(questions),
        "answerable_questions": len(answerable_questions),
        "unanswerable_questions": len(questions) - len(answerable_questions),
        "question_type_counts": dict(sorted(Counter(row["question_type"] for row in questions).items())),
        "corpus_object_type_counts": dict(sorted(Counter(row["object_type"] for row in corpus).items())),
        "corpus_page_type_counts": dict(sorted(Counter(row["page_type"] for row in corpus).items())),
        "missing_gold_evidence_ids": len(missing_gold_ids),
        "missing_gold_evidence_id_examples": missing_gold_ids[:20],
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUTPUT_DIR / "eval_corpus.jsonl", corpus)
    write_jsonl(OUTPUT_DIR / "eval_questions.jsonl", questions)
    (OUTPUT_DIR / "eval_corpus_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
