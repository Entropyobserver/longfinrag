#!/usr/bin/env python3
"""Evaluate retrieval with alternative chunk granularities.

This step does not rebuild PDF extraction. It uses the normalized object-level
evaluation corpus from step 01 and creates derived retrieval units:

  object: original paragraph/table/heading objects
  page: all retrieval objects on the same page
  page_window_3: previous/current/next page grouped around each page
  object_window_8: sliding windows of eight neighboring objects per document

Hits are evaluated by whether a retrieved chunk contains a gold evidence object
ID. Page recall is evaluated by whether the chunk covers a gold page.
"""

from __future__ import annotations

import argparse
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
OUTPUT_DIR = PROJECT_ROOT / "results" / "03_chunking"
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


def sorted_objects(corpus: list[dict]) -> list[dict]:
    def key(row: dict) -> tuple:
        object_id = row.get("object_id") or ""
        match = re.search(r"(paragraph|table|heading)(\d+)$", object_id)
        object_order = int(match.group(2)) if match else 9999
        return (str(row.get("document_id") or ""), int(row.get("page") or 0), object_order, object_id)

    return sorted(corpus, key=key)


def make_chunk(
    chunk_id: str,
    strategy: str,
    rows: list[dict],
    center_page: int | None = None,
) -> dict:
    pages = sorted({int(row["page"]) for row in rows if row.get("page") is not None})
    object_ids = [row["object_id"] for row in rows]
    text = "\n".join(row.get("text", "") for row in rows if row.get("text"))
    return {
        "chunk_id": chunk_id,
        "strategy": strategy,
        "document_id": rows[0].get("document_id") if rows else None,
        "report_year": rows[0].get("report_year") if rows else None,
        "pages": pages,
        "center_page": center_page,
        "member_object_ids": object_ids,
        "member_count": len(object_ids),
        "text": text,
    }


def build_object_chunks(corpus: list[dict]) -> list[dict]:
    return [
        make_chunk(
            chunk_id=row["object_id"],
            strategy="object",
            rows=[row],
            center_page=int(row["page"]) if row.get("page") is not None else None,
        )
        for row in corpus
    ]


def build_page_chunks(corpus: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in sorted_objects(corpus):
        groups[(row.get("document_id"), int(row.get("page") or 0))].append(row)
    return [
        make_chunk(f"{document_id}_p{page:03d}_page", "page", rows, center_page=page)
        for (document_id, page), rows in sorted(groups.items())
    ]


def build_page_window_chunks(corpus: list[dict], window: int = 1) -> list[dict]:
    by_doc_page = defaultdict(list)
    pages_by_doc = defaultdict(list)
    for row in sorted_objects(corpus):
        document_id = row.get("document_id")
        page = int(row.get("page") or 0)
        by_doc_page[(document_id, page)].append(row)
    for document_id, page in by_doc_page:
        pages_by_doc[document_id].append(page)

    chunks = []
    for document_id, pages in sorted(pages_by_doc.items()):
        page_set = set(pages)
        for center_page in sorted(page_set):
            rows = []
            for page in range(center_page - window, center_page + window + 1):
                rows.extend(by_doc_page.get((document_id, page), []))
            if rows:
                chunks.append(make_chunk(f"{document_id}_p{center_page:03d}_page_window_3", "page_window_3", rows, center_page))
    return chunks


def build_object_window_chunks(corpus: list[dict], size: int = 8, overlap: int = 2) -> list[dict]:
    by_doc = defaultdict(list)
    for row in sorted_objects(corpus):
        by_doc[row.get("document_id")].append(row)

    stride = max(1, size - overlap)
    chunks = []
    for document_id, rows in sorted(by_doc.items()):
        for start in range(0, len(rows), stride):
            window_rows = rows[start : start + size]
            if not window_rows:
                continue
            first_page = int(window_rows[0].get("page") or 0)
            chunks.append(make_chunk(f"{document_id}_objwin_{start:05d}", "object_window_8", window_rows, first_page))
    return chunks


def ranked_result(question: dict, strategy: str, chunks: list[dict], indices: np.ndarray, scores: np.ndarray) -> dict:
    top_k = []
    for rank, (idx, score) in enumerate(zip(indices[:TOP_K], scores[:TOP_K]), start=1):
        item = chunks[int(idx)]
        top_k.append(
            {
                "rank": rank,
                "chunk_id": item["chunk_id"],
                "score": float(score),
                "document_id": item.get("document_id"),
                "report_year": item.get("report_year"),
                "pages": item.get("pages", []),
                "center_page": item.get("center_page"),
                "member_object_ids": item.get("member_object_ids", []),
                "member_count": item.get("member_count", 0),
                "text": item.get("text", "")[:1200],
            }
        )
    return {
        "question_id": question["question_id"],
        "question_type": question["question_type"],
        "document_id": question.get("document_id"),
        "report_year": question.get("report_year"),
        "method": strategy,
        "gold_evidence_object_ids": question["gold_evidence_object_ids"],
        "gold_evidence_pages": question.get("gold_evidence_pages", []),
        "top_k": top_k,
    }


def run_bm25_year_filtered(chunks: list[dict], questions: list[dict], strategy: str) -> list[dict]:
    by_doc = defaultdict(list)
    for idx, row in enumerate(chunks):
        by_doc[row.get("document_id")].append((idx, row))

    indices_by_doc = {}
    for document_id, pairs in by_doc.items():
        local_indices = [idx for idx, _ in pairs]
        local_rows = [row for _, row in pairs]
        indices_by_doc[document_id] = (
            local_indices,
            BM25Okapi([tokenize(row["text"]) for row in local_rows]),
        )

    results = []
    for question in questions:
        document_id = question.get("document_id")
        local_indices, index = indices_by_doc[document_id]
        local_scores = np.array(index.get_scores(tokenize(question["question"])), dtype=float)
        order = np.argsort(local_scores)[::-1][:TOP_K]
        indices = np.array([local_indices[int(local_idx)] for local_idx in order])
        scores = local_scores[order]
        results.append(ranked_result(question, strategy, chunks, indices, scores))
    return results


def run_bm25_unrestricted(chunks: list[dict], questions: list[dict], strategy: str) -> list[dict]:
    index = BM25Okapi([tokenize(row["text"]) for row in chunks])
    results = []
    for question in questions:
        scores = np.array(index.get_scores(tokenize(question["question"])), dtype=float)
        indices = np.argsort(scores)[::-1][:TOP_K]
        results.append(ranked_result(question, strategy, chunks, indices, scores[indices]))
    return results


def object_hit_at(result: dict, k: int, all_hop: bool = False) -> bool:
    gold_ids = set(result["gold_evidence_object_ids"])
    retrieved_ids = set()
    for item in result["top_k"][:k]:
        retrieved_ids.update(item.get("member_object_ids", []))
    return gold_ids.issubset(retrieved_ids) if all_hop else bool(gold_ids & retrieved_ids)


def page_hit_at(result: dict, k: int, all_hop: bool = False) -> bool:
    gold_pages = {page for page in result.get("gold_evidence_pages", []) if page is not None}
    retrieved_pages = set()
    gold_doc = result.get("document_id")
    for item in result["top_k"][:k]:
        if item.get("document_id") == gold_doc:
            retrieved_pages.update(item.get("pages", []))
    return gold_pages.issubset(retrieved_pages) if all_hop else bool(gold_pages & retrieved_pages)


def reciprocal_rank(result: dict, all_hop: bool = False) -> float:
    for idx in range(1, len(result["top_k"]) + 1):
        if object_hit_at(result, idx, all_hop=all_hop):
            return 1.0 / idx
    return 0.0


def ndcg_at(result: dict, k: int) -> float:
    gold_ids = set(result["gold_evidence_object_ids"])
    if not gold_ids:
        return 0.0
    dcg = 0.0
    seen = set()
    for idx, item in enumerate(result["top_k"][:k], start=1):
        hits = gold_ids & set(item.get("member_object_ids", [])) - seen
        if hits:
            dcg += len(hits) / math.log2(idx + 1)
            seen.update(hits)
    ideal_hits = min(len(gold_ids), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def aggregate(results: list[dict], method: str) -> dict:
    return {
        "method": method,
        "n": len(results),
        "object_recall_at_1": sum(object_hit_at(row, 1) for row in results) / len(results),
        "object_recall_at_3": sum(object_hit_at(row, 3) for row in results) / len(results),
        "object_recall_at_5": sum(object_hit_at(row, 5) for row in results) / len(results),
        "object_recall_at_10": sum(object_hit_at(row, 10) for row in results) / len(results),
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


def multihop_rows(all_results: dict[str, list[dict]]) -> list[dict]:
    rows = []
    for method, results in all_results.items():
        group = [row for row in results if row["question_type"] == "multi_hop_cross_section"]
        if not group:
            continue
        rows.append(
            {
                "method": method,
                "n": len(group),
                "any_object_recall_at_10": sum(object_hit_at(row, 10) for row in group) / len(group),
                "all_object_recall_at_10": sum(object_hit_at(row, 10, all_hop=True) for row in group) / len(group),
                "any_page_recall_at_10": sum(page_hit_at(row, 10) for row in group) / len(group),
                "all_page_recall_at_10": sum(page_hit_at(row, 10, all_hop=True) for row in group) / len(group),
                "any_mrr": sum(reciprocal_rank(row) for row in group) / len(group),
                "all_mrr": sum(reciprocal_rank(row, all_hop=True) for row in group) / len(group),
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--setting",
        choices=["year", "unrestricted"],
        default="year",
        help="Use reference-year-filtered or unrestricted retrieval.",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=["object", "page", "page_window_3", "object_window_8"],
        default=["object", "page", "page_window_3", "object_window_8"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    corpus_file = CORPUS_DIR / "eval_corpus.jsonl"
    questions_file = CORPUS_DIR / "eval_questions.jsonl"
    if not corpus_file.exists() or not questions_file.exists():
        raise FileNotFoundError("Run 01_build_eval_corpus.py first.")

    corpus = load_jsonl(corpus_file)
    questions = [row for row in load_jsonl(questions_file) if row["is_answerable"] and row["gold_evidence_object_ids"]]

    builders = {
        "object": lambda: build_object_chunks(corpus),
        "page": lambda: build_page_chunks(corpus),
        "page_window_3": lambda: build_page_window_chunks(corpus, window=1),
        "object_window_8": lambda: build_object_window_chunks(corpus, size=8, overlap=2),
    }
    suffix = "_year" if args.setting == "year" else ""
    chunk_sets = {f"{strategy}_bm25{suffix}": builders[strategy]() for strategy in args.strategies}

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_results = {}
    chunk_stats = {}
    for method, chunks in chunk_sets.items():
        if args.setting == "year":
            results = run_bm25_year_filtered(chunks, questions, method)
        else:
            results = run_bm25_unrestricted(chunks, questions, method)
        all_results[method] = results
        chunk_stats[method] = {
            "chunks": len(chunks),
            "avg_member_objects": sum(row["member_count"] for row in chunks) / len(chunks),
            "avg_pages": sum(len(row["pages"]) for row in chunks) / len(chunks),
        }
        write_jsonl(OUTPUT_DIR / f"{method}_topk.jsonl", results)

    overall_rows = [aggregate(results, method) for method, results in all_results.items()]
    type_rows = by_type_rows(all_results)
    mh_rows = multihop_rows(all_results)
    output_tag = "chunking" if args.setting == "year" else "chunking_unrestricted"
    write_csv(OUTPUT_DIR / f"{output_tag}_overall.csv", overall_rows)
    write_csv(OUTPUT_DIR / f"{output_tag}_by_type.csv", type_rows)
    write_csv(OUTPUT_DIR / f"{output_tag}_multihop_metrics.csv", mh_rows)

    summary = {
        "setting": args.setting,
        "corpus_units": len(corpus),
        "answerable_questions": len(questions),
        "question_type_counts": dict(sorted(Counter(row["question_type"] for row in questions).items())),
        "chunk_stats": chunk_stats,
        "overall": overall_rows,
        "multihop": mh_rows,
        "evaluation_rule": "A chunk hit requires the retrieved chunk to contain a gold evidence object_id; page hit requires a gold page to be covered.",
    }
    (OUTPUT_DIR / f"{output_tag}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
