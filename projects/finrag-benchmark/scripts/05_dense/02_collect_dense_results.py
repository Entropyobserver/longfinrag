#!/usr/bin/env python3
"""Recompute dense retrieval summary tables from existing top-k files."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results" / "05_dense"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def hit_at(result: dict, k: int, all_hop: bool = False) -> bool:
    gold_ids = set(result.get("gold_evidence_object_ids", []))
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
        if item.get("page") is not None and item.get("document_id") == gold_doc
    }
    return gold_pages.issubset(retrieved_pages) if all_hop else bool(gold_pages & retrieved_pages)


def reciprocal_rank(result: dict, all_hop: bool = False) -> float:
    for idx in range(1, len(result["top_k"]) + 1):
        if hit_at(result, idx, all_hop=all_hop):
            return 1.0 / idx
    return 0.0


def ndcg_at(result: dict, k: int) -> float:
    gold_ids = set(result.get("gold_evidence_object_ids", []))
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


def main() -> None:
    topk_files = sorted(path for path in OUTPUT_DIR.glob("*_topk.jsonl") if path.is_file())
    if not topk_files:
        raise FileNotFoundError(f"No dense top-k files found in {OUTPUT_DIR}")

    all_results = {}
    skipped = {}
    for path in topk_files:
        method = path.stem.replace("_topk", "")
        try:
            rows = load_jsonl(path)
        except Exception as exc:
            skipped[str(path.name)] = repr(exc)
            continue
        if rows:
            all_results[method] = rows

    if not all_results:
        raise RuntimeError(f"No readable dense top-k files found in {OUTPUT_DIR}")

    overall_rows = [aggregate(rows, method) for method, rows in all_results.items()]
    type_rows = by_type_rows(all_results)
    mh_rows = multihop_rows(all_results)
    write_csv(OUTPUT_DIR / "dense_overall.csv", overall_rows)
    write_csv(OUTPUT_DIR / "dense_by_type.csv", type_rows)
    write_csv(OUTPUT_DIR / "dense_multihop_metrics.csv", mh_rows)

    first_results = next(iter(all_results.values()))
    summary = {
        "answerable_questions": len(first_results),
        "question_type_counts": dict(sorted(Counter(row["question_type"] for row in first_results).items())),
        "methods": list(all_results),
        "topk_files": [path.name for path in topk_files],
        "skipped": skipped,
        "overall": overall_rows,
        "multihop": mh_rows,
        "evaluation_rule": "A retrieval hit requires retrieved object_id to match a gold evidence object_id.",
    }
    (OUTPUT_DIR / "dense_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
