#!/usr/bin/env python3
"""Evaluate BM25 retrieval baselines."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = PROJECT_ROOT / "results" / "02_eval_corpus"
OUTPUT_DIR = PROJECT_ROOT / "results" / "04_bm25"
TOP_K = 10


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


def tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return [token for token in text.split() if len(token) > 2]


def ranked_result(question: dict, method: str, corpus: list[dict], indices: np.ndarray, scores: np.ndarray) -> dict:
    top_k = []
    for rank, (idx, score) in enumerate(zip(indices[:TOP_K], scores[:TOP_K]), start=1):
        item = corpus[int(idx)]
        top_k.append(
            {
                "rank": rank,
                "object_id": item["object_id"],
                "score": float(score),
                "document_id": item.get("document_id"),
                "report_year": item.get("report_year"),
                "page": item.get("page"),
                "object_type": item.get("object_type"),
                "page_type": item.get("page_type"),
                "text": item.get("text", "")[:1200],
            }
        )
    return {
        "question_id": question["question_id"],
        "question_type": question["question_type"],
        "document_id": question.get("document_id"),
        "report_year": question.get("report_year"),
        "method": method,
        "gold_evidence_object_ids": question["gold_evidence_object_ids"],
        "gold_evidence_pages": question.get("gold_evidence_pages", []),
        "top_k": top_k,
    }


def run_bm25(corpus: list[dict], questions: list[dict]) -> list[dict]:
    index = BM25Okapi([tokenize(row["text"]) for row in corpus])
    results = []
    for question in questions:
        scores = np.array(index.get_scores(tokenize(question["question"])), dtype=float)
        indices = np.argsort(scores)[::-1][:TOP_K]
        results.append(ranked_result(question, "bm25", corpus, indices, scores[indices]))
    return results


def run_bm25_year(corpus: list[dict], questions: list[dict]) -> list[dict]:
    by_doc = defaultdict(list)
    for idx, row in enumerate(corpus):
        by_doc[row.get("document_id")].append((idx, row))

    indexes = {}
    for document_id, pairs in by_doc.items():
        local_indices = [idx for idx, _ in pairs]
        local_rows = [row for _, row in pairs]
        indexes[document_id] = (local_indices, BM25Okapi([tokenize(row["text"]) for row in local_rows]))

    results = []
    for question in questions:
        local_indices, index = indexes[question.get("document_id")]
        local_scores = np.array(index.get_scores(tokenize(question["question"])), dtype=float)
        order = np.argsort(local_scores)[::-1][:TOP_K]
        indices = np.array([local_indices[int(local_idx)] for local_idx in order])
        results.append(ranked_result(question, "bm25_year", corpus, indices, local_scores[order]))
    return results


def hit_at(result: dict, k: int, all_hop: bool = False) -> bool:
    gold_ids = set(result["gold_evidence_object_ids"])
    retrieved = {item["object_id"] for item in result["top_k"][:k]}
    return gold_ids.issubset(retrieved) if all_hop else bool(gold_ids & retrieved)


def page_hit_at(result: dict, k: int, all_hop: bool = False) -> bool:
    gold_pages = {page for page in result.get("gold_evidence_pages", []) if page is not None}
    gold_doc = result.get("document_id")
    retrieved_pages = {
        item.get("page")
        for item in result["top_k"][:k]
        if item.get("page") is not None and item.get("document_id") == gold_doc
    }
    return gold_pages.issubset(retrieved_pages) if all_hop else bool(gold_pages & retrieved_pages)


def reciprocal_rank(result: dict, all_hop: bool = False) -> float:
    for idx in range(1, len(result["top_k"]) + 1):
        if hit_at(result, idx, all_hop=all_hop):
            return 1.0 / idx
    return 0.0


def ndcg_at(result: dict, k: int) -> float:
    gold_ids = set(result["gold_evidence_object_ids"])
    dcg = 0.0
    for idx, item in enumerate(result["top_k"][:k], start=1):
        if item["object_id"] in gold_ids:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(gold_ids), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def aggregate(results: list[dict], method: str) -> dict:
    return {
        "method": method,
        "n": len(results),
        "object_recall_at_1": sum(hit_at(row, 1) for row in results) / len(results),
        "object_recall_at_3": sum(hit_at(row, 3) for row in results) / len(results),
        "object_recall_at_5": sum(hit_at(row, 5) for row in results) / len(results),
        "object_recall_at_10": sum(hit_at(row, 10) for row in results) / len(results),
        "page_recall_at_1": sum(page_hit_at(row, 1) for row in results) / len(results),
        "page_recall_at_3": sum(page_hit_at(row, 3) for row in results) / len(results),
        "page_recall_at_5": sum(page_hit_at(row, 5) for row in results) / len(results),
        "page_recall_at_10": sum(page_hit_at(row, 10) for row in results) / len(results),
        "mrr": sum(reciprocal_rank(row) for row in results) / len(results),
        "ndcg_at_10": sum(ndcg_at(row, 10) for row in results) / len(results),
    }


def by_type_rows(all_results: dict[str, list[dict]]) -> list[dict]:
    rows = []
    for method, results in all_results.items():
        groups = defaultdict(list)
        for result in results:
            groups[result["question_type"]].append(result)
        for question_type, group in sorted(groups.items()):
            row = aggregate(group, method)
            row["question_type"] = question_type
            rows.append(row)
    return rows


def main() -> None:
    corpus = load_jsonl(CORPUS_DIR / "eval_corpus.jsonl")
    questions = [row for row in load_jsonl(CORPUS_DIR / "eval_questions.jsonl") if row["is_answerable"] and row["gold_evidence_object_ids"]]

    all_results = {
        "bm25": run_bm25(corpus, questions),
        "bm25_year": run_bm25_year(corpus, questions),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for method, results in all_results.items():
        write_jsonl(OUTPUT_DIR / f"{method}_topk.jsonl", results)

    overall_rows = [aggregate(results, method) for method, results in all_results.items()]
    type_rows = by_type_rows(all_results)
    write_csv(OUTPUT_DIR / "bm25_overall.csv", overall_rows)
    write_csv(OUTPUT_DIR / "bm25_by_type.csv", type_rows)

    summary = {
        "corpus_units": len(corpus),
        "answerable_questions": len(questions),
        "question_type_counts": dict(sorted(Counter(row["question_type"] for row in questions).items())),
        "overall": overall_rows,
        "evaluation_rule": "Object hit requires retrieved object_id to match a gold evidence object_id.",
    }
    (OUTPUT_DIR / "bm25_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
