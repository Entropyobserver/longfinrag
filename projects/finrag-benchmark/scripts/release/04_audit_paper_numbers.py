#!/usr/bin/env python3
"""Check the paper's headline numbers against machine-readable result files."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
IS_PUBLIC_SNAPSHOT = (ROOT / "data/longfinrag_v1.0.jsonl").is_file()
PAPER = ROOT / ("paper/main.tex" if IS_PUBLIC_SNAPSHOT else "paper/longfinrag_acl/main.tex")
OUTPUT = (
    ROOT / "results/aggregate/paper_number_audit.json"
    if IS_PUBLIC_SNAPSHOT
    else ROOT / "release/paper_number_audit.json"
)


def artifact(path: str) -> Path:
    requested = Path(path)
    if IS_PUBLIC_SNAPSHOT and requested.parts[0] == "results":
        candidate = ROOT / "results" / "aggregate" / Path(*requested.parts[1:])
        if candidate.exists():
            return candidate
        flat_candidate = ROOT / "results" / "aggregate" / requested.parts[1] / requested.name
        if flat_candidate.exists():
            return flat_candidate
        return candidate
    return ROOT / requested


def csv_rows(path: str) -> list[dict[str, str]]:
    with artifact(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def find(rows: list[dict[str, str]], field: str, value: str) -> dict[str, str]:
    return next(row for row in rows if row[field] == value)


def close(actual: float, expected: float, tolerance: float = 5e-7) -> None:
    if abs(actual - expected) > tolerance:
        raise AssertionError(f"{actual} != {expected}")


def main() -> None:
    paper = PAPER.read_text(encoding="utf-8")
    checks: list[dict[str, object]] = []

    corpus = json.loads(artifact("results/02_eval_corpus/eval_corpus_summary.json").read_text(encoding="utf-8"))
    objects = json.loads(artifact("results/01_data_preparation/00_pdf_extraction/04_objects/document_object_summary.json").read_text(encoding="utf-8"))
    checks.extend([
        {"claim": "benchmark items", "actual": corpus["questions"], "expected": 720},
        {"claim": "answerable items", "actual": corpus["answerable_questions"], "expected": 660},
        {"claim": "unanswerable items", "actual": corpus["unanswerable_questions"], "expected": 60},
        {"claim": "retrieval units", "actual": corpus["corpus_units"], "expected": 41736},
        {"claim": "layout objects", "actual": objects["all_document_objects.jsonl"]["rows"], "expected": 100150},
        {"claim": "pages", "actual": objects["all_document_objects.jsonl"]["pages"], "expected": 4369},
    ])

    bm25 = csv_rows("results/04_bm25/bm25_overall.csv")
    base = find(bm25, "method", "bm25")
    year = find(bm25, "method", "bm25_year")
    close(float(base["object_recall_at_10"]), 0.5242424242424243)
    close(float(year["object_recall_at_10"]), 0.7651515151515151)
    checks.append({"claim": "BM25 object R@10", "actual": [float(base["object_recall_at_10"]), float(year["object_recall_at_10"])], "expected": [0.5242424242424243, 0.7651515151515151]})

    hybrid = csv_rows("results/06_hybrid/hybrid_overall.csv")
    best_hybrid = max(float(row["object_recall_at_10"]) for row in hybrid)
    close(best_hybrid, 0.8454545454545455)
    checks.append({"claim": "best filtered object R@10", "actual": best_hybrid, "expected": 0.8454545454545455})

    multihop = csv_rows("results/03_chunking/chunking_multihop_metrics.csv")
    object_mh = find(multihop, "method", "object_bm25_year")
    close(float(object_mh["any_object_recall_at_10"]), 0.9111111111111111)
    close(float(object_mh["all_object_recall_at_10"]), 0.5333333333333333)
    checks.append({"claim": "BM25-year multi-hop any/all R@10", "actual": [float(object_mh["any_object_recall_at_10"]), float(object_mh["all_object_recall_at_10"])], "expected": [0.9111111111111111, 0.5333333333333333]})

    reranker = csv_rows("results/07_reranker/reranker_overall.csv")
    bm25_year_rerank = find(reranker, "method", "bm25_year__rerank")
    hybrid_e5_rerank = find(
        reranker,
        "method",
        "hybrid_rrf_bm25_year__intfloat__e5-large-v2_year__rerank",
    )
    close(float(bm25_year_rerank["recall_at_5"]), 0.7424242424242424)
    close(float(hybrid_e5_rerank["recall_at_5"]), 0.8151515151515152)
    close(float(year["object_recall_at_5"]), 0.6772727272727272)
    checks.append({
        "claim": "E2E retrieval object R@5",
        "actual": {
            "bm25_year": float(year["object_recall_at_5"]),
            "hybrid_e5_rerank": float(hybrid_e5_rerank["recall_at_5"]),
        },
        "expected": {"bm25_year": 0.6772727272727272, "hybrid_e5_rerank": 0.8151515151515152},
    })

    reranker_mh = csv_rows("results/07_reranker/reranker_multihop_metrics.csv")
    hybrid_bge_mh = find(
        reranker_mh,
        "method",
        "hybrid_rrf_bm25_year__BAAI__bge-m3_year__rerank",
    )
    close(float(hybrid_bge_mh["all_recall_at_10"]), 0.7444444444444445)
    checks.append({
        "claim": "best tested multi-evidence all-object R@10",
        "actual": float(hybrid_bge_mh["all_recall_at_10"]),
        "expected": 0.7444444444444445,
    })

    e2e = csv_rows("results/16_end_to_end/qa/evaluation/e2e_summary_v3.csv")
    expected_e2e = {
        "closed_book": 0.031818181818181815,
        "bm25_year_rag": 0.5893939393939394,
        "hybrid_rerank_rag": 0.7136363636363636,
        "oracle_evidence": 0.8242424242424242,
    }
    actual_e2e = {}
    for setting, expected in expected_e2e.items():
        row = next(row for row in e2e if row["setting"] == setting and row["question_type"] == "answerable")
        actual_e2e[setting] = float(row["answer_accuracy"])
        close(actual_e2e[setting], expected)
    checks.append({"claim": "end-to-end answerable accuracy", "actual": actual_e2e, "expected": expected_e2e})

    required_paper_strings = [
        "0.524 to 0.765", "0.845", "91.1\\%", "53.3\\%",
        "3.2\\%", "58.9\\%", "71.4\\%", "82.4\\%", "41,736", "100,150",
    ]
    missing = [value for value in required_paper_strings if value not in paper]
    if missing:
        raise AssertionError(f"Headline values missing from paper: {missing}")

    result = {
        "status": "passed",
        "checks": checks,
        "paper": PAPER.relative_to(ROOT).as_posix(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": "passed", "checks": len(checks), "output": str(OUTPUT)}, indent=2))


if __name__ == "__main__":
    main()
