#!/usr/bin/env python3
"""Evaluate adaptive retrieval, failure-risk prediction, and recovery effects."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import binomtest


DEFAULT_INPUT = Path("results/17_failure_aware_rag/adaptive_retrieval_topk.jsonl")
DEFAULT_CSV = Path("results/17_failure_aware_rag/adaptive_retrieval_metrics.csv")
DEFAULT_SUMMARY = Path("results/17_failure_aware_rag/adaptive_retrieval_evaluation.json")
DEFAULT_CASES = Path("results/17_failure_aware_rag/adaptive_retrieval_cases.csv")


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def object_hit(row: dict, field: str, k: int, all_hop: bool = False) -> bool:
    gold = set(row.get("gold_evidence_object_ids", []))
    retrieved = {item["object_id"] for item in row.get(field, [])[:k]}
    return gold.issubset(retrieved) if all_hop else bool(gold & retrieved)


def page_hit(row: dict, field: str, k: int, all_hop: bool = False) -> bool:
    gold_doc = row.get("document_id")
    gold_pages = set(row.get("gold_evidence_pages", []))
    retrieved = {
        item.get("page") for item in row.get(field, [])[:k]
        if item.get("document_id") == gold_doc and item.get("page") is not None
    }
    return gold_pages.issubset(retrieved) if all_hop else bool(gold_pages & retrieved)


def reciprocal_rank(row: dict, field: str, all_hop: bool = False) -> float:
    for k in range(1, len(row.get(field, [])) + 1):
        if object_hit(row, field, k, all_hop):
            return 1.0 / k
    return 0.0


def ndcg(row: dict, field: str, k: int = 10) -> float:
    gold = set(row.get("gold_evidence_object_ids", []))
    dcg = 0.0
    seen = set()
    for rank, item in enumerate(row.get(field, [])[:k], start=1):
        if item["object_id"] in gold and item["object_id"] not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(item["object_id"])
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(gold), k) + 1))
    return dcg / idcg if idcg else 0.0


def aggregate(rows: list[dict], field: str, method: str) -> dict:
    n = len(rows)
    return {
        "method": method,
        "n": n,
        "object_recall_at_1": sum(object_hit(row, field, 1) for row in rows) / n,
        "object_recall_at_10": sum(object_hit(row, field, 10) for row in rows) / n,
        "page_recall_at_1": sum(page_hit(row, field, 1) for row in rows) / n,
        "page_recall_at_10": sum(page_hit(row, field, 10) for row in rows) / n,
        "mrr": sum(reciprocal_rank(row, field) for row in rows) / n,
        "ndcg_at_10": sum(ndcg(row, field) for row in rows) / n,
        "abstention_rate": sum(bool(row.get("abstained")) for row in rows) / n if field == "top_k" else 0.0,
    }


def true_initial_failure(row: dict) -> str:
    if object_hit(row, "initial_top_k", 10, all_hop=True):
        return "no_failure"
    if len(row.get("gold_evidence_object_ids", [])) > 1 and object_hit(row, "initial_top_k", 10):
        return "missing_hop"
    if page_hit(row, "initial_top_k", 10):
        return "wrong_object"
    gold_doc = row.get("document_id")
    if any(item.get("document_id") == gold_doc for item in row.get("initial_top_k", [])):
        return "wrong_page"
    return "wrong_report"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)


def paired_significance(rows: list[dict], samples: int = 10000, seed: int = 2026) -> dict:
    initial = [float(object_hit(row, "initial_top_k", 10)) for row in rows]
    adaptive = [float(object_hit(row, "top_k", 10)) for row in rows]
    initial_only = sum(a > b for a, b in zip(initial, adaptive))
    adaptive_only = sum(b > a for a, b in zip(initial, adaptive))
    discordant = initial_only + adaptive_only
    mcnemar_p = binomtest(min(initial_only, adaptive_only), discordant, 0.5).pvalue if discordant else 1.0
    rng = random.Random(seed)
    differences = []
    n = len(rows)
    for _ in range(samples):
        indices = [rng.randrange(n) for _ in range(n)]
        differences.append(sum(adaptive[idx] - initial[idx] for idx in indices) / n)
    differences.sort()
    lower = differences[int(0.025 * samples)]
    upper = differences[min(samples - 1, int(0.975 * samples))]
    nonpositive = sum(value <= 0 for value in differences) / samples
    nonnegative = sum(value >= 0 for value in differences) / samples
    bootstrap_p = min(1.0, 2.0 * min(nonpositive, nonnegative))
    return {
        "metric": "object_recall_at_10",
        "difference": sum(adaptive) / n - sum(initial) / n,
        "paired_bootstrap_samples": samples,
        "paired_bootstrap_95_ci": [lower, upper],
        "paired_bootstrap_two_sided_p": bootstrap_p,
        "mcnemar_initial_only": initial_only,
        "mcnemar_adaptive_only": adaptive_only,
        "mcnemar_exact_two_sided_p": mcnemar_p,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    args = parser.parse_args()

    all_rows = load_jsonl(args.input)
    rows = [row for row in all_rows if row.get("is_answerable", True)]
    unanswerable = [row for row in all_rows if not row.get("is_answerable", True)]
    metrics = [
        aggregate(rows, "initial_top_k", "initial_unrestricted_rrf"),
        aggregate(rows, "top_k", "failure_aware_adaptive"),
    ]
    multihop = [row for row in rows if row.get("question_type") == "multi_hop_cross_section"]
    multihop_metrics = []
    for field, method in (("initial_top_k", "initial_unrestricted_rrf"), ("top_k", "failure_aware_adaptive")):
        multihop_metrics.append({
            "method": method,
            "n": len(multihop),
            "any_object_recall_at_10": sum(object_hit(row, field, 10) for row in multihop) / len(multihop),
            "all_object_recall_at_10": sum(object_hit(row, field, 10, True) for row in multihop) / len(multihop),
            "any_page_recall_at_10": sum(page_hit(row, field, 10) for row in multihop) / len(multihop),
            "all_page_recall_at_10": sum(page_hit(row, field, 10, True) for row in multihop) / len(multihop),
        })

    case_rows = []
    true_counts = Counter()
    predicted_counts = Counter()
    action_effects: dict[str, Counter] = defaultdict(Counter)
    recovered = 0
    harmed = 0
    attempted = 0
    abstained_correct = 0
    abstained_incorrect = 0
    for row in rows:
        true_label = true_initial_failure(row)
        risks = row["detection"].get("predicted_risks", [])
        initial_hit = object_hit(row, "initial_top_k", 10, all_hop=True)
        final_hit = object_hit(row, "top_k", 10, all_hop=True)
        changed = row.get("recovery_actions") != ["accept_initial"]
        true_counts[true_label] += 1
        predicted_counts.update(risks or ["no_predicted_risk"])
        attempted += int(changed)
        recovered += int(not initial_hit and final_hit)
        harmed += int(initial_hit and not final_hit)
        if row.get("abstained"):
            abstained_correct += int(not final_hit)
            abstained_incorrect += int(final_hit)
        action_key = "|".join(row.get("recovery_actions", []))
        action_effects[action_key]["n"] += 1
        action_effects[action_key]["recovered"] += int(not initial_hit and final_hit)
        action_effects[action_key]["harmed"] += int(initial_hit and not final_hit)
        case_rows.append({
            "question_id": row["question_id"],
            "question_type": row.get("question_type"),
            "true_initial_failure": true_label,
            "predicted_risks": "|".join(risks) if risks else "no_predicted_risk",
            "recovery_actions": "|".join(row.get("recovery_actions", [])),
            "initial_all_gold_hit": initial_hit,
            "final_all_gold_hit": final_hit,
            "recovered": not initial_hit and final_hit,
            "harmed": initial_hit and not final_hit,
            "abstained": row.get("abstained", False),
            "report_concentration": row["detection"].get("report_concentration"),
            "page_concentration": row["detection"].get("page_concentration"),
            "object_coverage": row["detection"].get("object_coverage"),
        })

    write_csv(args.metrics, metrics)
    write_csv(args.cases, case_rows)
    summary = {
        "overall": metrics,
        "multihop": multihop_metrics,
        "true_initial_failure_counts": dict(sorted(true_counts.items())),
        "predicted_risk_counts": dict(sorted(predicted_counts.items())),
        "recovery": {
            "attempted": attempted,
            "recovered_all_gold": recovered,
            "harmed_previous_all_gold_hits": harmed,
            "net_all_gold_change": recovered - harmed,
            "by_action": {
                action: dict(counts) for action, counts in sorted(
                    action_effects.items(), key=lambda item: (-item[1]["n"], item[0])
                )
            },
        },
        "significance": paired_significance(rows),
        "abstention": {
            "answerable_questions": len(rows),
            "answerable_abstained": sum(bool(row.get("abstained")) for row in rows),
            "answerable_abstention_rate": sum(bool(row.get("abstained")) for row in rows) / len(rows),
            "unanswerable_questions": len(unanswerable),
            "unanswerable_abstained": sum(bool(row.get("abstained")) for row in unanswerable),
            "safe_abstention_rate_on_unanswerable": (
                sum(bool(row.get("abstained")) for row in unanswerable) / len(unanswerable)
                if unanswerable else None
            ),
            "abstained_despite_final_gold_complete": abstained_incorrect,
        },
        "methodological_note": "Gold evidence is used only in this evaluation script, never by the adaptive routing policy.",
        "case_details": str(args.cases),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
