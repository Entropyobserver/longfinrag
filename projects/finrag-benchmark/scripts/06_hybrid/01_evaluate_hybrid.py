#!/usr/bin/env python3
"""Fuse BM25 and dense retrieval results with reciprocal rank fusion."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = PROJECT_ROOT / "results" / "02_eval_corpus"
BM25_DIR = PROJECT_ROOT / "results" / "04_bm25"
DENSE_DIR = PROJECT_ROOT / "results" / "05_dense"
OUTPUT_DIR = PROJECT_ROOT / "results" / "06_hybrid"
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


def dense_files(setting: str) -> list[Path]:
    files = sorted(path for path in DENSE_DIR.glob("*_topk.jsonl") if path.is_file())
    if setting == "year":
        return [path for path in files if path.name.endswith("_year_topk.jsonl")]
    return [path for path in files if not path.name.endswith("_year_topk.jsonl")]


def fuse_pair(bm25_rows: list[dict], dense_rows: list[dict], method: str) -> list[dict]:
    dense_by_qid = {row["question_id"]: row for row in dense_rows}
    fused = []
    for bm25_row in bm25_rows:
        dense_row = dense_by_qid.get(bm25_row["question_id"])
        if not dense_row:
            continue
        scores = defaultdict(float)
        objects = {}
        for source_row in [bm25_row, dense_row]:
            for item in source_row["top_k"]:
                object_id = item["object_id"]
                scores[object_id] += 1.0 / (RRF_K + int(item["rank"]))
                objects.setdefault(object_id, dict(item))
        top_items = []
        for rank, (object_id, score) in enumerate(sorted(scores.items(), key=lambda pair: pair[1], reverse=True)[:TOP_K], start=1):
            item = objects[object_id]
            item["rank"] = rank
            item["score"] = score
            item["rrf_score"] = score
            top_items.append(item)
        fused.append(
            {
                "question_id": bm25_row["question_id"],
                "question_type": bm25_row["question_type"],
                "document_id": bm25_row.get("document_id"),
                "report_year": bm25_row.get("report_year"),
                "method": method,
                "gold_evidence_object_ids": bm25_row["gold_evidence_object_ids"],
                "gold_evidence_pages": bm25_row.get("gold_evidence_pages", []),
                "top_k": top_items,
            }
        )
    return fused


def hit_at(result: dict, k: int) -> bool:
    gold_ids = set(result["gold_evidence_object_ids"])
    retrieved = {item["object_id"] for item in result["top_k"][:k]}
    return bool(gold_ids & retrieved)


def page_hit_at(result: dict, k: int) -> bool:
    gold_pages = {page for page in result.get("gold_evidence_pages", []) if page is not None}
    gold_doc = result.get("document_id")
    retrieved_pages = {
        item.get("page")
        for item in result["top_k"][:k]
        if item.get("page") is not None and item.get("document_id") == gold_doc
    }
    return bool(gold_pages & retrieved_pages)


def reciprocal_rank(result: dict) -> float:
    for idx in range(1, len(result["top_k"]) + 1):
        if hit_at(result, idx):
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--setting",
        choices=["year", "unrestricted"],
        default="year",
        help="Fuse either reference-year-filtered or unrestricted retrieval results.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    suffix = "_year" if args.setting == "year" else ""
    bm25_file = BM25_DIR / f"bm25{suffix}_topk.jsonl"
    if not bm25_file.exists():
        raise FileNotFoundError(f"Missing BM25 input: {bm25_file}")
    selected_dense_files = dense_files(args.setting)
    if not selected_dense_files:
        raise FileNotFoundError(f"No dense top-k files found for setting={args.setting}.")

    bm25_rows = load_jsonl(bm25_file)
    all_results = {}
    for dense_file in selected_dense_files:
        dense_rows = load_jsonl(dense_file)
        dense_method = dense_file.stem.replace("_topk", "")
        method = f"hybrid_rrf_bm25{suffix}__{dense_method}"
        rows = fuse_pair(bm25_rows, dense_rows, method)
        all_results[method] = rows

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for method, rows in all_results.items():
        write_jsonl(OUTPUT_DIR / f"{method}_topk.jsonl", rows)

    overall_rows = [aggregate(rows, method) for method, rows in all_results.items()]
    type_rows = by_type_rows(all_results)
    output_tag = "hybrid" if args.setting == "year" else "hybrid_unrestricted"
    write_csv(OUTPUT_DIR / f"{output_tag}_overall.csv", overall_rows)
    write_csv(OUTPUT_DIR / f"{output_tag}_by_type.csv", type_rows)

    summary = {
        "setting": args.setting,
        "bm25_input": str(bm25_file.relative_to(PROJECT_ROOT)),
        "dense_inputs": [str(path.relative_to(PROJECT_ROOT)) for path in selected_dense_files],
        "overall": overall_rows,
        "fusion": f"reciprocal_rank_fusion_k_{RRF_K}",
    }
    (OUTPUT_DIR / f"{output_tag}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
