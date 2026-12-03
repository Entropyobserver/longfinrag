#!/usr/bin/env python3
"""Rerank existing top-k retrieval outputs with a cross-encoder."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = PROJECT_ROOT / "results" / "02_eval_corpus"
BM25_DIR = PROJECT_ROOT / "results" / "04_bm25"
DENSE_DIR = PROJECT_ROOT / "results" / "05_dense"
HYBRID_DIR = PROJECT_ROOT / "results" / "06_hybrid"
OUTPUT_ROOT = PROJECT_ROOT / "results" / "07_reranker"
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", name)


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


def load_questions() -> dict[str, dict]:
    questions = load_jsonl(CORPUS_DIR / "eval_questions.jsonl")
    return {row["question_id"]: row for row in questions}


def reciprocal_rank(result: dict, all_hop: bool = False) -> float:
    gold_ids = set(result["gold_evidence_object_ids"])
    if not gold_ids:
        return 0.0
    retrieved = [item["object_id"] for item in result["top_k"]]
    if all_hop:
        for idx in range(1, len(retrieved) + 1):
            if gold_ids.issubset(set(retrieved[:idx])):
                return 1.0 / idx
        return 0.0
    for idx, object_id in enumerate(retrieved, start=1):
        if object_id in gold_ids:
            return 1.0 / idx
    return 0.0


def hit_at(result: dict, k: int, all_hop: bool = False) -> bool:
    gold_ids = set(result["gold_evidence_object_ids"])
    if not gold_ids:
        return False
    retrieved = {item["object_id"] for item in result["top_k"][:k]}
    return gold_ids.issubset(retrieved) if all_hop else bool(gold_ids & retrieved)


def page_hit_at(result: dict, k: int, all_hop: bool = False) -> bool:
    gold_pages = {page for page in result.get("gold_evidence_pages", []) if page is not None}
    if not gold_pages:
        return False
    gold_doc = result.get("document_id")
    retrieved_pages = {
        item.get("page")
        for item in result["top_k"][:k]
        if item.get("page") is not None and (not gold_doc or item.get("document_id") == gold_doc)
    }
    return gold_pages.issubset(retrieved_pages) if all_hop else bool(gold_pages & retrieved_pages)


def ndcg_at(result: dict, k: int) -> float:
    gold_ids = set(result["gold_evidence_object_ids"])
    if not gold_ids:
        return 0.0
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
        "recall_at_1": sum(hit_at(row, 1) for row in results) / len(results),
        "recall_at_3": sum(hit_at(row, 3) for row in results) / len(results),
        "recall_at_5": sum(hit_at(row, 5) for row in results) / len(results),
        "recall_at_10": sum(hit_at(row, 10) for row in results) / len(results),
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
                "any_recall_at_5": sum(hit_at(row, 5) for row in group) / len(group),
                "any_recall_at_10": sum(hit_at(row, 10) for row in group) / len(group),
                "all_recall_at_5": sum(hit_at(row, 5, all_hop=True) for row in group) / len(group),
                "all_recall_at_10": sum(hit_at(row, 10, all_hop=True) for row in group) / len(group),
                "any_page_recall_at_5": sum(page_hit_at(row, 5) for row in group) / len(group),
                "any_page_recall_at_10": sum(page_hit_at(row, 10) for row in group) / len(group),
                "all_page_recall_at_5": sum(page_hit_at(row, 5, all_hop=True) for row in group) / len(group),
                "all_page_recall_at_10": sum(page_hit_at(row, 10, all_hop=True) for row in group) / len(group),
                "any_mrr": sum(reciprocal_rank(row) for row in group) / len(group),
                "all_mrr": sum(reciprocal_rank(row, all_hop=True) for row in group) / len(group),
            }
        )
    return rows


def rerank_file(
    input_file: Path,
    questions: dict[str, dict],
    reranker: CrossEncoder,
    batch_size: int,
    reranker_model: str,
) -> list[dict]:
    rows = load_jsonl(input_file)
    pairs = []
    pair_refs = []
    for row_idx, row in enumerate(rows):
        question_text = questions[row["question_id"]]["question"]
        for item_idx, item in enumerate(row["top_k"]):
            pairs.append((question_text, item.get("text", "")))
            pair_refs.append((row_idx, item_idx))

    scores = reranker.predict(pairs, batch_size=batch_size, show_progress_bar=True)
    for score, (row_idx, item_idx) in zip(scores, pair_refs):
        rows[row_idx]["top_k"][item_idx]["reranker_score"] = float(score)

    source_method = rows[0].get("method", input_file.stem.replace("_topk", "")) if rows else input_file.stem
    reranker_suffix = "" if reranker_model == DEFAULT_RERANKER else f"__{safe_name(reranker_model)}"
    method = f"{source_method}__rerank{reranker_suffix}"
    for row in rows:
        row["method"] = method
        row["top_k"] = sorted(row["top_k"], key=lambda item: item.get("reranker_score", item.get("score", 0.0)), reverse=True)
        for rank, item in enumerate(row["top_k"], start=1):
            item["rank"] = rank
    return rows


def discover_inputs() -> list[Path]:
    inputs = []
    for directory in [BM25_DIR, DENSE_DIR, HYBRID_DIR]:
        if directory.exists():
            inputs.extend(sorted(directory.glob("*_topk.jsonl")))
    return inputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Run the reranker in FP16 on CUDA to reduce memory use and runtime.",
    )
    parser.add_argument("--inputs", nargs="*", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Non-default rerankers use a model-named subdirectory by default.",
    )
    return parser.parse_args()


def display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def main() -> None:
    args = parse_args()
    questions = load_questions()
    input_files = args.inputs if args.inputs else discover_inputs()
    if not input_files:
        raise FileNotFoundError("No *_topk.jsonl files found. Run retrieval or embedding steps first.")

    if args.fp16 and not torch.cuda.is_available():
        raise RuntimeError("--fp16 requires a CUDA-capable GPU.")

    reranker = CrossEncoder(args.reranker_model)
    if args.fp16:
        reranker.model.half()
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = OUTPUT_ROOT if args.reranker_model == DEFAULT_RERANKER else OUTPUT_ROOT / safe_name(args.reranker_model)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}
    for input_file in input_files:
        rows = rerank_file(input_file, questions, reranker, args.batch_size, args.reranker_model)
        method = rows[0]["method"] if rows else input_file.stem
        all_results[method] = rows
        write_jsonl(output_dir / f"{safe_name(method)}_topk.jsonl", rows)

    overall_rows = [aggregate(rows, method) for method, rows in all_results.items()]
    type_rows = by_type_rows(all_results)
    mh_rows = multihop_rows(all_results)
    write_csv(output_dir / "reranker_overall.csv", overall_rows)
    write_csv(output_dir / "reranker_by_type.csv", type_rows)
    write_csv(output_dir / "reranker_multihop_metrics.csv", mh_rows)

    summary = {
        "reranker_model": args.reranker_model,
        "precision": "fp16" if args.fp16 else "fp32",
        "inputs": [display_path(path) for path in input_files],
        "methods": list(all_results.keys()),
        "overall": overall_rows,
        "multihop": mh_rows,
        "evaluation_rule": "Reranked results are evaluated by gold evidence object_id.",
    }
    summary["output_dir"] = display_path(output_dir)
    (output_dir / "reranker_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
