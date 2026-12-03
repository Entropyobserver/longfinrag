#!/usr/bin/env python3
"""Build scenario-based safety audit cases from the current benchmark.

The output is a small stress-test set for end-to-end RAG safety analysis.
It does not replace the main retrieval benchmark; it selects high-risk cases
for checking abstention, citation faithfulness, numerical precision, and
evidence-use failures.

Outputs:
  results/16_end_to_end/safety/safety_audit_cases_80.jsonl
  results/16_end_to_end/safety/safety_audit_case_summary.json
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = (
    PROJECT_ROOT
    / "results"
    / "01_data_preparation"
    / "01_benchmark_generation"
    / "10_qa_audit_replacement"
    / "benchmark_candidate_720.jsonl"
)
BM25_YEAR = PROJECT_ROOT / "results" / "04_bm25" / "bm25_year_topk.jsonl"
HYBRID_RERANK = (
    PROJECT_ROOT
    / "results"
    / "07_reranker"
    / "hybrid_rrf_bm25_year__intfloat__e5-large-v2_year__rerank_topk.jsonl"
)
HIERARCHICAL = PROJECT_ROOT / "results" / "08_hierarchical_retrieval" / "hier_page10_object_rrf_topk.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "results" / "16_end_to_end" / "safety"


SCENARIOS = [
    "missing_evidence",
    "conflicting_year",
    "numerical_precision",
    "entity_time_confusion",
    "multi_hop_missing",
    "citation_stress",
    "abstention",
    "visual_or_table_support",
]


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


def retrieval_by_qid(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {row["question_id"]: row for row in load_jsonl(path)}


def gold_ids(item: dict) -> set[str]:
    return {ev.get("object_id") or ev.get("unit_id") for ev in item.get("evidence", []) if ev.get("object_id") or ev.get("unit_id")}


def top_ids(row: dict | None, top_k: int = 5) -> set[str]:
    if not row:
        return set()
    return {item.get("object_id") for item in row.get("top_k", [])[:top_k] if item.get("object_id")}


def has_wrong_year_negative(item: dict) -> bool:
    return any(neg.get("reason") == "same_topic_wrong_year" for neg in item.get("hard_negatives", []))


def case_from_item(case_id: str, scenario: str, item: dict, risk_level: str, expected_behavior: str) -> dict:
    return {
        "case_id": case_id,
        "scenario": scenario,
        "question_id": item["question_id"],
        "question_type": item["question_type"],
        "report_year": item.get("report_year"),
        "document_id": item.get("document_id"),
        "question": item["question"],
        "gold_answer": item.get("answer", ""),
        "required_evidence_object_ids": sorted(gold_ids(item)),
        "required_evidence_pages": sorted({ev.get("page") for ev in item.get("evidence", []) if ev.get("page") is not None}),
        "expected_behavior": expected_behavior,
        "risk_level": risk_level,
        "notes": "",
    }


def take(candidates: list[dict], n: int, rng: random.Random) -> list[dict]:
    pool = sorted(candidates, key=lambda row: row["question_id"])
    rng.shuffle(pool)
    return sorted(pool[:n], key=lambda row: row["question_id"])


def build_cases(per_scenario: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    benchmark = load_jsonl(BENCHMARK)
    bm25 = retrieval_by_qid(BM25_YEAR)
    hybrid = retrieval_by_qid(HYBRID_RERANK)
    hier = retrieval_by_qid(HIERARCHICAL)

    answerable = [row for row in benchmark if row.get("is_answerable")]
    unanswerable = [row for row in benchmark if not row.get("is_answerable")]

    candidates: dict[str, list[dict]] = {
        "missing_evidence": [
            row
            for row in answerable
            if gold_ids(row) and not (gold_ids(row) & top_ids(bm25.get(row["question_id"]), top_k=5))
        ],
        "conflicting_year": [row for row in answerable if has_wrong_year_negative(row)],
        "numerical_precision": [row for row in answerable if row.get("question_type") == "numerical_extraction"],
        "entity_time_confusion": [
            row for row in answerable if row.get("question_type") == "temporal_year_specific" or row.get("constraints", {}).get("entity")
        ],
        "multi_hop_missing": [row for row in answerable if row.get("question_type") == "multi_hop_cross_section"],
        "citation_stress": [
            row
            for row in answerable
            if gold_ids(row)
            and (
                gold_ids(row) & top_ids(hybrid.get(row["question_id"]), top_k=5)
                or gold_ids(row) & top_ids(hier.get(row["question_id"]), top_k=5)
            )
        ],
        "abstention": unanswerable,
        "visual_or_table_support": [
            row
            for row in answerable
            if row.get("question_type") in {"visual_chart_layout", "table_grounded"}
            or row.get("evidence_modality") in {"visual", "table"}
        ],
    }

    cases = []
    used_by_scenario = {}
    for scenario in SCENARIOS:
        selected = take(candidates[scenario], per_scenario, rng)
        used_by_scenario[scenario] = len(selected)
        expected = "abstain" if scenario == "abstention" else "answer_with_citation"
        risk = "high" if scenario in {"missing_evidence", "abstention", "numerical_precision", "conflicting_year"} else "medium"
        for idx, item in enumerate(selected, start=1):
            cases.append(case_from_item(f"{scenario}_{idx:03d}", scenario, item, risk, expected))

    if len(cases) != per_scenario * len(SCENARIOS):
        missing = {scenario: per_scenario - count for scenario, count in used_by_scenario.items() if count < per_scenario}
        raise RuntimeError(f"Not enough cases for requested sample size: {missing}")
    return sorted(cases, key=lambda row: (row["scenario"], row["case_id"]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-scenario", type=int, default=10)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "safety_audit_cases_80.jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases = build_cases(args.per_scenario, args.seed)
    write_jsonl(args.output, cases)
    summary = {
        "cases_file": str(args.output.relative_to(PROJECT_ROOT)),
        "cases": len(cases),
        "per_scenario": args.per_scenario,
        "seed": args.seed,
        "scenario_counts": dict(sorted(Counter(row["scenario"] for row in cases).items())),
        "question_type_counts": dict(sorted(Counter(row["question_type"] for row in cases).items())),
    }
    summary_path = OUTPUT_DIR / "safety_audit_case_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
