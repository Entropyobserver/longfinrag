#!/usr/bin/env python3
"""Evaluate dense embedding retrievers with gold evidence object_ids."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = PROJECT_ROOT / "results" / "02_eval_corpus"
OUTPUT_DIR = PROJECT_ROOT / "results" / "05_dense"
TOP_K = 10


DEFAULT_MODELS = [
    "intfloat/e5-large-v2",
    "BAAI/bge-m3",
    "Qwen/Qwen3-Embedding-0.6B",
]


def safe_name(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", model_name)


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


def is_e5(model_name: str) -> bool:
    return "e5" in model_name.lower()


def is_qwen3_embedding(model_name: str) -> bool:
    name = model_name.lower()
    return "qwen3" in name and "embedding" in name


def is_arctic_embedding(model_name: str) -> bool:
    return "snowflake-arctic-embed" in model_name.lower()


def passage_texts(model_name: str, corpus: list[dict]) -> list[str]:
    if is_e5(model_name):
        return ["passage: " + row["text"] for row in corpus]
    return [row["text"] for row in corpus]


def query_texts(model_name: str, questions: list[dict]) -> list[str]:
    if is_e5(model_name):
        return ["query: " + row["question"] for row in questions]
    if is_qwen3_embedding(model_name):
        instruction = "Instruct: Given a question about annual reports, retrieve the relevant passage that answers the question.\nQuery: "
        return [instruction + row["question"] for row in questions]
    return [row["question"] for row in questions]


def encode_or_load(
    model: SentenceTransformer,
    model_name: str,
    corpus: list[dict],
    batch_size: int,
    precision: str,
) -> np.ndarray:
    cache_dir = OUTPUT_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{safe_name(model_name)}__corpus_embeddings.npy"
    metadata_file = cache_dir / f"{safe_name(model_name)}__corpus_meta.json"
    fingerprint = hashlib.sha256()
    for row in corpus:
        fingerprint.update(str(row["object_id"]).encode("utf-8"))
        fingerprint.update(b"\0")
        fingerprint.update(str(row.get("text", "")).encode("utf-8"))
        fingerprint.update(b"\0")
    metadata = {
        "model": model_name,
        "rows": len(corpus),
        "corpus_sha256": fingerprint.hexdigest(),
        "max_seq_length": model.max_seq_length,
        "precision": precision,
    }

    if cache_file.exists() and metadata_file.exists():
        cached_metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        if cached_metadata == metadata:
            return np.load(cache_file)

    embeddings = model.encode(
        passage_texts(model_name, corpus),
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    np.save(cache_file, embeddings)
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return embeddings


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


def run_dense(
    model_name: str,
    corpus: list[dict],
    questions: list[dict],
    batch_size: int,
    year_filter: bool = False,
    offline: bool = False,
    max_seq_length: int | None = None,
    fp16: bool = False,
) -> list[dict]:
    if offline:
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    model = SentenceTransformer(model_name)
    if max_seq_length is not None:
        model.max_seq_length = max_seq_length
    precision = "fp32"
    if fp16:
        if not str(model.device).startswith("cuda"):
            raise RuntimeError("--fp16 requires a CUDA device.")
        model.half()
        precision = "fp16"
    corpus_embeddings = encode_or_load(model, model_name, corpus, batch_size, precision)
    query_encode_args = {
        "batch_size": batch_size,
        "convert_to_numpy": True,
        "normalize_embeddings": True,
        "show_progress_bar": True,
    }
    if is_arctic_embedding(model_name):
        query_encode_args["prompt_name"] = "query"
    query_embeddings = model.encode(query_texts(model_name, questions), **query_encode_args)

    scores = query_embeddings @ corpus_embeddings.T
    results = []
    method = safe_name(model_name)
    if year_filter:
        method = f"{method}_year"
    doc_ids = np.array([row.get("document_id") for row in corpus], dtype=object)
    for row_idx, question in enumerate(questions):
        row_scores = scores[row_idx].copy()
        if year_filter:
            row_scores[doc_ids != question.get("document_id")] = -np.inf
        indices = np.argsort(row_scores)[::-1][:TOP_K]
        results.append(ranked_result(question, method, corpus, indices, row_scores[indices]))
    return results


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--year-filter", action="store_true", help="Restrict retrieval to the gold report/document year.")
    parser.add_argument("--offline", action="store_true", help="Load models only from the local Hugging Face cache.")
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=None,
        help="Optional tokenizer length limit. The value is recorded in the embedding cache metadata.",
    )
    parser.add_argument("--fp16", action="store_true", help="Use FP16 model weights on CUDA.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    corpus = load_jsonl(CORPUS_DIR / "eval_corpus.jsonl")
    questions = [
        row
        for row in load_jsonl(CORPUS_DIR / "eval_questions.jsonl")
        if row["is_answerable"] and row["gold_evidence_object_ids"]
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_results = {}
    skipped = {}
    for model_name in args.models:
        method = safe_name(model_name)
        if args.year_filter:
            method = f"{method}_year"
        try:
            results = run_dense(
                model_name,
                corpus,
                questions,
                args.batch_size,
                year_filter=args.year_filter,
                offline=args.offline,
                max_seq_length=args.max_seq_length,
                fp16=args.fp16,
            )
        except Exception as exc:
            skipped[model_name] = repr(exc)
            continue
        all_results[method] = results
        write_jsonl(OUTPUT_DIR / f"{method}_topk.jsonl", results)

    if not all_results:
        summary = {"methods": [], "skipped": skipped}
        (OUTPUT_DIR / "dense_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    overall_rows = [aggregate(results, method) for method, results in all_results.items()]
    type_rows = by_type_rows(all_results)
    mh_rows = multihop_rows(all_results)
    write_csv(OUTPUT_DIR / "dense_overall.csv", overall_rows)
    write_csv(OUTPUT_DIR / "dense_by_type.csv", type_rows)
    write_csv(OUTPUT_DIR / "dense_multihop_metrics.csv", mh_rows)
    summary = {
        "corpus_units": len(corpus),
        "answerable_questions": len(questions),
        "question_type_counts": dict(sorted(Counter(row["question_type"] for row in questions).items())),
        "max_seq_length": args.max_seq_length,
        "precision": "fp16" if args.fp16 else "fp32",
        "methods": list(all_results.keys()),
        "skipped": skipped,
        "overall": overall_rows,
        "multihop": mh_rows,
        "evaluation_rule": "A retrieval hit requires retrieved object_id to match a gold evidence object_id.",
    }
    (OUTPUT_DIR / "dense_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
