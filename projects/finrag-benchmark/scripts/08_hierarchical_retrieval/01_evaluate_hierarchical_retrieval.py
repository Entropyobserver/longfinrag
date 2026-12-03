#!/usr/bin/env python3
"""Evaluate a simple page-to-object hierarchical retrieval baseline.

The baseline reuses page-level retrieval from the chunking experiment:

  question -> top pages in the correct annual report -> objects on those pages

Objects from the retrieved pages are then ranked with query-object BM25. A
second variant fuses page rank and object rank with reciprocal rank fusion.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from rank_bm25 import BM25Okapi


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = PROJECT_ROOT / "results" / "02_eval_corpus"
OUTPUT_DIR = PROJECT_ROOT / "results" / "08_hierarchical_retrieval"
TOP_K = 10
RRF_K = 60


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


def page_key(document_id: str, page: int) -> tuple[str, int]:
    return (document_id, int(page))


def build_objects_by_page(corpus: list[dict]) -> dict[tuple[str, int], list[dict]]:
    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in corpus:
        if row.get("page") is None:
            continue
        groups[page_key(row["document_id"], row["page"])].append(row)
    return groups


def candidate_objects(page_result: dict, objects_by_page: dict[tuple[str, int], list[dict]]) -> tuple[list[dict], dict[str, int]]:
    candidates = []
    page_rank_by_object = {}
    seen = set()
    for page_item in page_result.get("top_k", [])[:TOP_K]:
        document_id = page_item.get("document_id")
        pages = page_item.get("pages", [])
        page_rank = int(page_item.get("rank", TOP_K + 1))
        for page in pages:
            for obj in objects_by_page.get(page_key(document_id, page), []):
                object_id = obj["object_id"]
                if object_id in seen:
                    continue
                seen.add(object_id)
                candidates.append(obj)
                page_rank_by_object[object_id] = min(page_rank, page_rank_by_object.get(object_id, page_rank))
    return candidates, page_rank_by_object


def rank_objects(question: dict, page_result: dict, objects_by_page: dict[tuple[str, int], list[dict]], method: str) -> list[dict]:
    candidates, page_rank_by_object = candidate_objects(page_result, objects_by_page)
    if not candidates:
        return []

    query_tokens = tokenize(question["question"])
    index = BM25Okapi([tokenize(row.get("text", "")) for row in candidates])
    scores = list(index.get_scores(query_tokens))
    object_rank_order = sorted(range(len(candidates)), key=lambda idx: scores[idx], reverse=True)
    object_rank_by_id = {
        candidates[idx]["object_id"]: rank
        for rank, idx in enumerate(object_rank_order, start=1)
    }

    if method.endswith("_object_bm25"):
        ranked_indices = object_rank_order
        final_scores = {candidates[idx]["object_id"]: float(scores[idx]) for idx in ranked_indices}
    elif method.endswith("_object_rrf"):
        final_scores = {}
        for idx, obj in enumerate(candidates):
            object_id = obj["object_id"]
            final_scores[object_id] = (
                1.0 / (RRF_K + page_rank_by_object[object_id])
                + 1.0 / (RRF_K + object_rank_by_id[object_id])
            )
        ranked_indices = sorted(range(len(candidates)), key=lambda idx: final_scores[candidates[idx]["object_id"]], reverse=True)
    else:
        raise ValueError(f"Unknown method: {method}")

    top_items = []
    for rank, idx in enumerate(ranked_indices[:TOP_K], start=1):
        obj = candidates[idx]
        object_id = obj["object_id"]
        top_items.append(
            {
                "rank": rank,
                "object_id": object_id,
                "document_id": obj.get("document_id"),
                "report_year": obj.get("report_year"),
                "page": obj.get("page"),
                "object_type": obj.get("object_type"),
                "page_type": obj.get("page_type"),
                "score": final_scores[object_id],
                "page_rank": page_rank_by_object[object_id],
                "object_bm25_rank": object_rank_by_id[object_id],
                "text_preview": obj.get("text", "")[:500],
            }
        )
    return top_items


def make_result(question: dict, page_result: dict, objects_by_page: dict[tuple[str, int], list[dict]], method: str) -> dict:
    return {
        "question_id": question["question_id"],
        "question_type": question["question_type"],
        "document_id": question.get("document_id"),
        "report_year": question.get("report_year"),
        "method": method,
        "gold_evidence_object_ids": question["gold_evidence_object_ids"],
        "gold_evidence_pages": question.get("gold_evidence_pages", []),
        "top_k": rank_objects(question, page_result, objects_by_page, method),
    }


def hit_at(result: dict, k: int, all_hop: bool = False) -> bool:
    gold_ids = set(result["gold_evidence_object_ids"])
    retrieved = {item["object_id"] for item in result["top_k"][:k]}
    return gold_ids.issubset(retrieved) if all_hop else bool(gold_ids & retrieved)


def page_hit_at(result: dict, k: int, all_hop: bool = False) -> bool:
    gold_pages = {page for page in result.get("gold_evidence_pages", []) if page is not None}
    gold_doc = result.get("document_id")
    retrieved = {
        item.get("page")
        for item in result["top_k"][:k]
        if item.get("page") is not None and item.get("document_id") == gold_doc
    }
    return gold_pages.issubset(retrieved) if all_hop else bool(gold_pages & retrieved)


def reciprocal_rank(result: dict, all_hop: bool = False) -> float:
    for idx in range(1, len(result["top_k"]) + 1):
        if hit_at(result, idx, all_hop=all_hop):
            return 1.0 / idx
    return 0.0


def ndcg_at(result: dict, k: int) -> float:
    gold_ids = set(result["gold_evidence_object_ids"])
    dcg = 0.0
    seen = set()
    for idx, item in enumerate(result["top_k"][:k], start=1):
        object_id = item["object_id"]
        if object_id in gold_ids and object_id not in seen:
            dcg += 1.0 / math.log2(idx + 1)
            seen.add(object_id)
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
                "any_object_recall_at_10": sum(hit_at(row, 10) for row in group) / len(group),
                "all_object_recall_at_10": sum(hit_at(row, 10, all_hop=True) for row in group) / len(group),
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
        help="Use reference-year-filtered or unrestricted page retrieval.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    page_filename = "page_bm25_year_topk.jsonl" if args.setting == "year" else "page_bm25_topk.jsonl"
    page_retrieval = PROJECT_ROOT / "results" / "03_chunking" / page_filename
    corpus_file = CORPUS_DIR / "eval_corpus.jsonl"
    questions_file = CORPUS_DIR / "eval_questions.jsonl"
    if not corpus_file.exists() or not questions_file.exists():
        raise FileNotFoundError("Run scripts/02_eval_corpus/01_build_eval_corpus.py first.")
    if not page_retrieval.exists():
        raise FileNotFoundError(f"Missing page retrieval input: {page_retrieval}")

    corpus = load_jsonl(corpus_file)
    questions = [
        row
        for row in load_jsonl(questions_file)
        if row.get("is_answerable") and row.get("gold_evidence_object_ids")
    ]
    page_results = {row["question_id"]: row for row in load_jsonl(page_retrieval)}
    objects_by_page = build_objects_by_page(corpus)

    method_prefix = "hier_page10" if args.setting == "year" else "hier_unrestricted_page10"
    methods = [f"{method_prefix}_object_bm25", f"{method_prefix}_object_rrf"]
    all_results = {}
    for method in methods:
        rows = []
        for question in questions:
            page_result = page_results.get(question["question_id"])
            if not page_result:
                continue
            rows.append(make_result(question, page_result, objects_by_page, method))
        all_results[method] = rows

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for method, rows in all_results.items():
        write_jsonl(OUTPUT_DIR / f"{method}_topk.jsonl", rows)

    overall_rows = [aggregate(rows, method) for method, rows in all_results.items()]
    type_rows = by_type_rows(all_results)
    mh_rows = multihop_rows(all_results)
    output_tag = "hierarchical" if args.setting == "year" else "hierarchical_unrestricted"
    write_csv(OUTPUT_DIR / f"{output_tag}_overall.csv", overall_rows)
    write_csv(OUTPUT_DIR / f"{output_tag}_by_type.csv", type_rows)
    write_csv(OUTPUT_DIR / f"{output_tag}_multihop_metrics.csv", mh_rows)

    summary = {
        "setting": args.setting,
        "page_retrieval_input": str(page_retrieval.relative_to(PROJECT_ROOT)),
        "corpus_units": len(corpus),
        "answerable_questions": len(questions),
        "question_type_counts": dict(sorted(Counter(row["question_type"] for row in questions).items())),
        "overall": overall_rows,
        "multihop": mh_rows,
        "evaluation_rule": f"Retrieve top-10 pages with BM25 ({args.setting}), then rank objects only within those pages.",
    }
    (OUTPUT_DIR / f"{output_tag}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
