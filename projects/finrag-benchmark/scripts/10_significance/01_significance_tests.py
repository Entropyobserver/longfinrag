#!/usr/bin/env python3
"""Comprehensive paired significance tests for retrieval results.

The script reads existing top-k outputs and evaluates the predefined
comparison families used by the paper without rerunning retrieval.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results" / "10_significance"
N_BOOTSTRAP = 10_000
RANDOM_SEED = 13


METHOD_FILES = {
    "chunk_object_year": PROJECT_ROOT / "results" / "03_chunking" / "object_bm25_year_topk.jsonl",
    "chunk_page_year": PROJECT_ROOT / "results" / "03_chunking" / "page_bm25_year_topk.jsonl",
    "chunk_page_window_year": PROJECT_ROOT / "results" / "03_chunking" / "page_window_3_bm25_year_topk.jsonl",
    "chunk_object_window_year": PROJECT_ROOT / "results" / "03_chunking" / "object_window_8_bm25_year_topk.jsonl",
    "bm25": PROJECT_ROOT / "results" / "04_bm25" / "bm25_topk.jsonl",
    "bm25_year": PROJECT_ROOT / "results" / "04_bm25" / "bm25_year_topk.jsonl",
    "bge_m3": PROJECT_ROOT / "results" / "05_dense" / "BAAI__bge-m3_topk.jsonl",
    "bge_m3_year": PROJECT_ROOT / "results" / "05_dense" / "BAAI__bge-m3_year_topk.jsonl",
    "e5": PROJECT_ROOT / "results" / "05_dense" / "intfloat__e5-large-v2_topk.jsonl",
    "e5_year": PROJECT_ROOT / "results" / "05_dense" / "intfloat__e5-large-v2_year_topk.jsonl",
    "qwen3": PROJECT_ROOT / "results" / "05_dense" / "Qwen__Qwen3-Embedding-0.6B_topk.jsonl",
    "qwen3_year": PROJECT_ROOT
    / "results"
    / "05_dense"
    / "Qwen__Qwen3-Embedding-0.6B_year_topk.jsonl",
    "hybrid_bm25_bge": PROJECT_ROOT
    / "results"
    / "06_hybrid"
    / "hybrid_rrf_bm25__BAAI__bge-m3_topk.jsonl",
    "hybrid_bm25_e5": PROJECT_ROOT
    / "results"
    / "06_hybrid"
    / "hybrid_rrf_bm25__intfloat__e5-large-v2_topk.jsonl",
    "hybrid_bm25_qwen3": PROJECT_ROOT
    / "results"
    / "06_hybrid"
    / "hybrid_rrf_bm25__Qwen__Qwen3-Embedding-0.6B_topk.jsonl",
    "hybrid_bm25_bge_year": PROJECT_ROOT
    / "results"
    / "06_hybrid"
    / "hybrid_rrf_bm25_year__BAAI__bge-m3_year_topk.jsonl",
    "hybrid_bm25_e5_year": PROJECT_ROOT
    / "results"
    / "06_hybrid"
    / "hybrid_rrf_bm25_year__intfloat__e5-large-v2_year_topk.jsonl",
    "hybrid_bm25_qwen3_year": PROJECT_ROOT
    / "results"
    / "06_hybrid"
    / "hybrid_rrf_bm25_year__Qwen__Qwen3-Embedding-0.6B_year_topk.jsonl",
    "hier_bm25": PROJECT_ROOT
    / "results"
    / "08_hierarchical_retrieval"
    / "hier_unrestricted_page10_object_bm25_topk.jsonl",
    "hier_rrf": PROJECT_ROOT
    / "results"
    / "08_hierarchical_retrieval"
    / "hier_unrestricted_page10_object_rrf_topk.jsonl",
    "hier_bm25_year": PROJECT_ROOT
    / "results"
    / "08_hierarchical_retrieval"
    / "hier_page10_object_bm25_topk.jsonl",
    "hier_rrf_year": PROJECT_ROOT
    / "results"
    / "08_hierarchical_retrieval"
    / "hier_page10_object_rrf_topk.jsonl",
    "bm25_year_rerank": PROJECT_ROOT / "results" / "07_reranker" / "bm25_year__rerank_topk.jsonl",
    "bge_m3_year_rerank": PROJECT_ROOT
    / "results"
    / "07_reranker"
    / "BAAI__bge-m3_year__rerank_topk.jsonl",
    "e5_year_rerank": PROJECT_ROOT
    / "results"
    / "07_reranker"
    / "intfloat__e5-large-v2_year__rerank_topk.jsonl",
    "qwen3_year_rerank": PROJECT_ROOT
    / "results"
    / "07_reranker"
    / "Qwen__Qwen3-Embedding-0.6B_year__rerank_topk.jsonl",
    "hybrid_bm25_bge_year_rerank": PROJECT_ROOT
    / "results"
    / "07_reranker"
    / "hybrid_rrf_bm25_year__BAAI__bge-m3_year__rerank_topk.jsonl",
    "hybrid_bm25_e5_year_rerank": PROJECT_ROOT
    / "results"
    / "07_reranker"
    / "hybrid_rrf_bm25_year__intfloat__e5-large-v2_year__rerank_topk.jsonl",
    "hybrid_bm25_qwen3_year_rerank": PROJECT_ROOT
    / "results"
    / "07_reranker"
    / "hybrid_rrf_bm25_year__Qwen__Qwen3-Embedding-0.6B_year__rerank_topk.jsonl",
}

COMPARISONS = [
    # Retrieval-unit comparisons against the object-level baseline.
    ("chunking_effect", "object_to_page_chunk", "chunk_object_year", "chunk_page_year"),
    ("chunking_effect", "object_to_page_window_chunk", "chunk_object_year", "chunk_page_window_year"),
    ("chunking_effect", "object_to_object_window_chunk", "chunk_object_year", "chunk_object_window_year"),
    ("chunking_effect", "page_to_page_window_chunk", "chunk_page_year", "chunk_page_window_year"),
    ("chunking_effect", "page_to_object_window_chunk", "chunk_page_year", "chunk_object_window_year"),
    # Matched unrestricted versus oracle reference-year-filtered retrieval.
    ("filtering_effect", "bm25_to_bm25_year", "bm25", "bm25_year"),
    ("filtering_effect", "bge_m3_to_bge_m3_year", "bge_m3", "bge_m3_year"),
    ("filtering_effect", "e5_to_e5_year", "e5", "e5_year"),
    ("filtering_effect", "qwen3_to_qwen3_year", "qwen3", "qwen3_year"),
    ("filtering_effect", "hybrid_bge_to_hybrid_bge_year", "hybrid_bm25_bge", "hybrid_bm25_bge_year"),
    ("filtering_effect", "hybrid_e5_to_hybrid_e5_year", "hybrid_bm25_e5", "hybrid_bm25_e5_year"),
    ("filtering_effect", "hybrid_qwen3_to_hybrid_qwen3_year", "hybrid_bm25_qwen3", "hybrid_bm25_qwen3_year"),
    ("filtering_effect", "hier_bm25_to_hier_bm25_year", "hier_bm25", "hier_bm25_year"),
    ("filtering_effect", "hier_rrf_to_hier_rrf_year", "hier_rrf", "hier_rrf_year"),
    # Method effects when all reports are searched.
    ("unrestricted_method_effect", "bm25_to_bge_m3", "bm25", "bge_m3"),
    ("unrestricted_method_effect", "bm25_to_e5", "bm25", "e5"),
    ("unrestricted_method_effect", "bm25_to_qwen3", "bm25", "qwen3"),
    ("unrestricted_method_effect", "bm25_to_hybrid_bge", "bm25", "hybrid_bm25_bge"),
    ("unrestricted_method_effect", "bm25_to_hybrid_e5", "bm25", "hybrid_bm25_e5"),
    ("unrestricted_method_effect", "bm25_to_hybrid_qwen3", "bm25", "hybrid_bm25_qwen3"),
    ("unrestricted_method_effect", "bge_m3_to_hybrid_bge", "bge_m3", "hybrid_bm25_bge"),
    ("unrestricted_method_effect", "e5_to_hybrid_e5", "e5", "hybrid_bm25_e5"),
    ("unrestricted_method_effect", "qwen3_to_hybrid_qwen3", "qwen3", "hybrid_bm25_qwen3"),
    ("unrestricted_method_effect", "bge_m3_to_e5", "bge_m3", "e5"),
    ("unrestricted_method_effect", "bge_m3_to_qwen3", "bge_m3", "qwen3"),
    ("unrestricted_method_effect", "bm25_to_hier_bm25", "bm25", "hier_bm25"),
    ("unrestricted_method_effect", "bm25_to_hier_rrf", "bm25", "hier_rrf"),
    ("unrestricted_method_effect", "hier_bm25_to_hier_rrf", "hier_bm25", "hier_rrf"),
    # Method effects after the correct report year is supplied.
    ("filtered_method_effect", "bm25_year_to_bge_m3_year", "bm25_year", "bge_m3_year"),
    ("filtered_method_effect", "bm25_year_to_e5_year", "bm25_year", "e5_year"),
    ("filtered_method_effect", "bm25_year_to_qwen3_year", "bm25_year", "qwen3_year"),
    ("filtered_method_effect", "bm25_year_to_hybrid_bge_year", "bm25_year", "hybrid_bm25_bge_year"),
    ("filtered_method_effect", "bm25_year_to_hybrid_e5_year", "bm25_year", "hybrid_bm25_e5_year"),
    ("filtered_method_effect", "bm25_year_to_hybrid_qwen3_year", "bm25_year", "hybrid_bm25_qwen3_year"),
    ("filtered_method_effect", "bge_m3_year_to_hybrid_bge_year", "bge_m3_year", "hybrid_bm25_bge_year"),
    ("filtered_method_effect", "e5_year_to_hybrid_e5_year", "e5_year", "hybrid_bm25_e5_year"),
    ("filtered_method_effect", "qwen3_year_to_hybrid_qwen3_year", "qwen3_year", "hybrid_bm25_qwen3_year"),
    ("filtered_method_effect", "bge_m3_year_to_e5_year", "bge_m3_year", "e5_year"),
    ("filtered_method_effect", "bge_m3_year_to_qwen3_year", "bge_m3_year", "qwen3_year"),
    ("filtered_method_effect", "hybrid_e5_year_to_hybrid_bge_year", "hybrid_bm25_e5_year", "hybrid_bm25_bge_year"),
    ("filtered_method_effect", "hybrid_e5_year_to_hybrid_qwen3_year", "hybrid_bm25_e5_year", "hybrid_bm25_qwen3_year"),
    ("filtered_method_effect", "bm25_year_to_hier_bm25_year", "bm25_year", "hier_bm25_year"),
    ("filtered_method_effect", "bm25_year_to_hier_rrf_year", "bm25_year", "hier_rrf_year"),
    ("filtered_method_effect", "hier_bm25_year_to_hier_rrf_year", "hier_bm25_year", "hier_rrf_year"),
    ("filtered_method_effect", "hybrid_e5_year_to_hier_rrf_year", "hybrid_bm25_e5_year", "hier_rrf_year"),
    # Reranking effects for each filtered top-10 candidate set.
    ("reranking_effect", "bm25_year_to_rerank", "bm25_year", "bm25_year_rerank"),
    ("reranking_effect", "bge_m3_year_to_rerank", "bge_m3_year", "bge_m3_year_rerank"),
    ("reranking_effect", "e5_year_to_rerank", "e5_year", "e5_year_rerank"),
    ("reranking_effect", "qwen3_year_to_rerank", "qwen3_year", "qwen3_year_rerank"),
    ("reranking_effect", "hybrid_bge_year_to_rerank", "hybrid_bm25_bge_year", "hybrid_bm25_bge_year_rerank"),
    ("reranking_effect", "hybrid_e5_year_to_rerank", "hybrid_bm25_e5_year", "hybrid_bm25_e5_year_rerank"),
    ("reranking_effect", "hybrid_qwen3_year_to_rerank", "hybrid_bm25_qwen3_year", "hybrid_bm25_qwen3_year_rerank"),
]


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def object_rank(row: dict, k: int) -> int | None:
    gold_ids = set(row.get("gold_evidence_object_ids", []))
    for item in row.get("top_k", [])[:k]:
        retrieved_ids = {item.get("object_id")} | set(item.get("member_object_ids", []))
        if gold_ids & retrieved_ids:
            return int(item.get("rank", 0)) or None
    return None


def page_rank(row: dict, k: int) -> int | None:
    gold_pages = {page for page in row.get("gold_evidence_pages", []) if page is not None}
    gold_doc = row.get("document_id")
    for item in row.get("top_k", [])[:k]:
        retrieved_pages = {item.get("page")} | set(item.get("pages", []))
        if item.get("document_id") == gold_doc and gold_pages & retrieved_pages:
            return int(item.get("rank", 0)) or None
    return None


def per_query_scores(row: dict) -> dict[str, float]:
    obj_rank_10 = object_rank(row, 10)
    page_rank_10 = page_rank(row, 10)
    obj_rank_1 = object_rank(row, 1)
    page_rank_1 = page_rank(row, 1)
    return {
        "object_recall@1": 1.0 if obj_rank_1 is not None else 0.0,
        "object_recall@10": 1.0 if obj_rank_10 is not None else 0.0,
        "page_recall@1": 1.0 if page_rank_1 is not None else 0.0,
        "page_recall@10": 1.0 if page_rank_10 is not None else 0.0,
        "mrr": 1.0 / obj_rank_10 if obj_rank_10 is not None else 0.0,
    }


def multihop_any_all(row: dict, k: int = 10) -> tuple[float, float]:
    gold_ids = set(row.get("gold_evidence_object_ids", []))
    retrieved_ids: set[str] = set()
    for item in row.get("top_k", [])[:k]:
        object_id = item.get("object_id")
        if object_id:
            retrieved_ids.add(object_id)
        retrieved_ids.update(item.get("member_object_ids", []))
    matched = gold_ids & retrieved_ids
    return (1.0 if matched else 0.0, 1.0 if gold_ids and gold_ids <= retrieved_ids else 0.0)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def paired_bootstrap(
    a_scores: list[float],
    b_scores: list[float],
    n_samples: int = N_BOOTSTRAP,
    seed: int = RANDOM_SEED,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    diffs = np.asarray(b_scores, dtype=float) - np.asarray(a_scores, dtype=float)
    n = diffs.shape[0]
    sample_indices = rng.integers(0, n, size=(n_samples, n))
    deltas = diffs[sample_indices].mean(axis=1)
    ci_low, ci_high = np.quantile(deltas, [0.025, 0.975])
    # Add one simulated extreme outcome so finite Monte Carlo sampling never
    # reports an impossible p-value of exactly zero.
    p_lower = float((np.count_nonzero(deltas <= 0.0) + 1) / (n_samples + 1))
    p_upper = float((np.count_nonzero(deltas >= 0.0) + 1) / (n_samples + 1))
    p_value = min(1.0, 2.0 * min(p_lower, p_upper))
    return {
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "bootstrap_p": p_value,
    }


def mcnemar_exact(a_scores: list[float], b_scores: list[float]) -> dict[str, float | int]:
    a_correct_b_wrong = 0
    a_wrong_b_correct = 0
    for a_score, b_score in zip(a_scores, b_scores):
        a_hit = bool(a_score)
        b_hit = bool(b_score)
        if a_hit and not b_hit:
            a_correct_b_wrong += 1
        elif not a_hit and b_hit:
            a_wrong_b_correct += 1

    n_discordant = a_correct_b_wrong + a_wrong_b_correct
    if n_discordant == 0:
        p_value = 1.0
    else:
        tail = min(a_correct_b_wrong, a_wrong_b_correct)
        prob = sum(math.comb(n_discordant, i) for i in range(tail + 1)) * (0.5**n_discordant)
        p_value = min(1.0, 2.0 * prob)

    return {
        "a_correct_b_wrong": a_correct_b_wrong,
        "a_wrong_b_correct": a_wrong_b_correct,
        "mcnemar_p": p_value,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    method_rows: dict[str, dict[str, dict]] = {}
    for method, path in METHOD_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing retrieval file for {method}: {path}")
        rows = load_jsonl(path)
        method_rows[method] = {row["question_id"]: row for row in rows}

    output_rows: list[dict] = []
    detailed: dict[str, list[dict]] = {}
    metrics = ["object_recall@1", "object_recall@10", "page_recall@1", "page_recall@10", "mrr"]
    family_sizes: dict[str, int] = {}
    for family, _, _, _ in COMPARISONS:
        family_sizes[family] = family_sizes.get(family, 0) + 1
    family_sizes["multihop_completeness"] = 1

    for family, comparison_name, method_a, method_b in COMPARISONS:
        common_qids = sorted(set(method_rows[method_a]) & set(method_rows[method_b]))
        if not common_qids:
            raise ValueError(f"No shared question IDs for {method_a} and {method_b}")

        a_per_query = {qid: per_query_scores(method_rows[method_a][qid]) for qid in common_qids}
        b_per_query = {qid: per_query_scores(method_rows[method_b][qid]) for qid in common_qids}
        detailed[comparison_name] = []
        correction_factor = family_sizes[family]

        for metric in metrics:
            a_scores = [a_per_query[qid][metric] for qid in common_qids]
            b_scores = [b_per_query[qid][metric] for qid in common_qids]
            score_a = mean(a_scores)
            score_b = mean(b_scores)
            delta = score_b - score_a
            bootstrap = paired_bootstrap(a_scores, b_scores)
            mcnemar = (
                mcnemar_exact(a_scores, b_scores)
                if metric.endswith("recall@1") or metric.endswith("recall@10")
                else {"a_correct_b_wrong": "", "a_wrong_b_correct": "", "mcnemar_p": ""}
            )
            significant = bootstrap["ci_low"] > 0.0 or bootstrap["ci_high"] < 0.0
            better = method_b if delta > 0 else method_a if delta < 0 else "tie"

            row = {
                "family": family,
                "family_size": correction_factor,
                "comparison": comparison_name,
                "metric": metric,
                "method_a": method_a,
                "method_b": method_b,
                "n": len(common_qids),
                "score_a": round(score_a, 6),
                "score_b": round(score_b, 6),
                "delta_b_minus_a": round(delta, 6),
                "ci_low": round(bootstrap["ci_low"], 6),
                "ci_high": round(bootstrap["ci_high"], 6),
                "bootstrap_p": round(bootstrap["bootstrap_p"], 6),
                "bootstrap_p_bonferroni": round(min(1.0, bootstrap["bootstrap_p"] * correction_factor), 6),
                "a_correct_b_wrong": mcnemar["a_correct_b_wrong"],
                "a_wrong_b_correct": mcnemar["a_wrong_b_correct"],
                "mcnemar_p": round(mcnemar["mcnemar_p"], 6) if mcnemar["mcnemar_p"] != "" else "",
                "mcnemar_p_bonferroni": (
                    round(min(1.0, mcnemar["mcnemar_p"] * correction_factor), 6)
                    if mcnemar["mcnemar_p"] != ""
                    else ""
                ),
                "better": better,
                "significant_95": significant,
                "significant_95_bonferroni": min(1.0, bootstrap["bootstrap_p"] * correction_factor) < 0.05,
            }
            output_rows.append(row)
            detailed[comparison_name].append(row)

    multihop_rows = [
        row
        for row in method_rows["bm25_year"].values()
        if row.get("question_type") == "multi_hop_cross_section"
    ]
    any_scores: list[float] = []
    all_scores: list[float] = []
    for row in sorted(multihop_rows, key=lambda item: item["question_id"]):
        any_hit, all_hit = multihop_any_all(row)
        any_scores.append(any_hit)
        all_scores.append(all_hit)
    bootstrap = paired_bootstrap(any_scores, all_scores)
    mcnemar = mcnemar_exact(any_scores, all_scores)
    comparison_name = "multihop_any_to_all_bm25_year"
    multihop_result = {
        "family": "multihop_completeness",
        "family_size": 1,
        "comparison": comparison_name,
        "metric": "object_recall@10",
        "method_a": "any_hop_bm25_year",
        "method_b": "all_hop_bm25_year",
        "n": len(any_scores),
        "score_a": round(mean(any_scores), 6),
        "score_b": round(mean(all_scores), 6),
        "delta_b_minus_a": round(mean(all_scores) - mean(any_scores), 6),
        "ci_low": round(bootstrap["ci_low"], 6),
        "ci_high": round(bootstrap["ci_high"], 6),
        "bootstrap_p": round(bootstrap["bootstrap_p"], 6),
        "bootstrap_p_bonferroni": round(bootstrap["bootstrap_p"], 6),
        "a_correct_b_wrong": mcnemar["a_correct_b_wrong"],
        "a_wrong_b_correct": mcnemar["a_wrong_b_correct"],
        "mcnemar_p": round(mcnemar["mcnemar_p"], 6),
        "mcnemar_p_bonferroni": round(mcnemar["mcnemar_p"], 6),
        "better": "any_hop_bm25_year",
        "significant_95": bootstrap["ci_low"] > 0.0 or bootstrap["ci_high"] < 0.0,
        "significant_95_bonferroni": bootstrap["bootstrap_p"] < 0.05,
    }
    output_rows.append(multihop_result)
    detailed[comparison_name] = [multihop_result]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT_DIR / "significance_tests.csv", output_rows)
    with (OUTPUT_DIR / "significance_tests.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "n_bootstrap": N_BOOTSTRAP,
                "random_seed": RANDOM_SEED,
                "bootstrap_p_value": "two-sided paired bootstrap with finite-sample add-one correction",
                "method_files": {key: str(value.relative_to(PROJECT_ROOT)) for key, value in METHOD_FILES.items()},
                "comparisons": COMPARISONS,
                "additional_comparisons": ["multihop_any_to_all_bm25_year"],
                "multiple_comparison_correction": {
                    "method": "Bonferroni",
                    "comparison_family_sizes": family_sizes,
                    "note": "Adjusted p-values are computed within each predefined comparison family for each reported metric.",
                },
                "results": detailed,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print(
        json.dumps(
            {
                "output_csv": str((OUTPUT_DIR / "significance_tests.csv").relative_to(PROJECT_ROOT)),
                "output_json": str((OUTPUT_DIR / "significance_tests.json").relative_to(PROJECT_ROOT)),
                "comparisons": len(COMPARISONS) + 1,
                "comparison_family_sizes": family_sizes,
                "rows": len(output_rows),
                "bootstrap_samples": N_BOOTSTRAP,
                "multiple_comparison_correction": "Bonferroni",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
