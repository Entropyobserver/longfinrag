#!/usr/bin/env python3
"""Evaluate held-out lexical sufficiency thresholds and recovery cost proxies."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
from pathlib import Path

from scipy.stats import binomtest


DEFAULT_INPUT = Path("results/17_failure_aware_rag/heldout_eval/adaptive_policy_topk.jsonl")
DEFAULT_FOLDS = Path("results/17_failure_aware_rag/heldout_eval/year_grouped_folds.json")
DEFAULT_RECOVERY = Path("results/17_failure_aware_rag/heldout_eval/recovery_policy_summary.json")
DEFAULT_CURVE = Path("results/17_failure_aware_rag/heldout_eval/abstention_cost_curve.csv")
DEFAULT_SUMMARY = Path("results/17_failure_aware_rag/heldout_eval/abstention_cost_summary.json")


def load_adaptive_module():
    path = Path(__file__).with_name("08_run_adaptive_retrieval.py")
    spec = importlib.util.spec_from_file_location("adaptive_retrieval", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def complete_gold(row: dict) -> bool:
    if not row.get("is_answerable"):
        return False
    gold = set(row.get("gold_evidence_object_ids", []))
    retrieved = {item["object_id"] for item in row.get("top_k", [])[:10]}
    return gold.issubset(retrieved)


def sufficiency_score(module, row: dict) -> float:
    requirements = row.get("requirements") or [row["question"]]
    scores = [
        max((module.lexical_coverage(requirement, item.get("text", "")) for item in row.get("top_k", [])[:5]), default=0.0)
        for requirement in requirements
    ]
    return min(scores) if scores else 0.0


def paired_significance(rows: list[dict], complete: bool, samples: int = 10000, seed: int = 2026) -> dict:
    answerable = [row for row in rows if row.get("is_answerable")]
    initial = []
    adaptive = []
    for row in answerable:
        gold = set(row.get("gold_evidence_object_ids", []))
        initial_ids = {item["object_id"] for item in row.get("initial_top_k", [])[:10]}
        adaptive_ids = {item["object_id"] for item in row.get("top_k", [])[:10]}
        initial.append(float(gold.issubset(initial_ids) if complete else bool(gold & initial_ids)))
        adaptive.append(float(gold.issubset(adaptive_ids) if complete else bool(gold & adaptive_ids)))
    initial_only = sum(a > b for a, b in zip(initial, adaptive))
    adaptive_only = sum(b > a for a, b in zip(initial, adaptive))
    discordant = initial_only + adaptive_only
    mcnemar_p = binomtest(min(initial_only, adaptive_only), discordant, 0.5).pvalue if discordant else 1.0
    rng = random.Random(seed)
    n = len(answerable)
    differences = []
    for _ in range(samples):
        indices = [rng.randrange(n) for _ in range(n)]
        differences.append(sum(adaptive[idx] - initial[idx] for idx in indices) / n)
    differences.sort()
    nonpositive = sum(value <= 0 for value in differences) / samples
    nonnegative = sum(value >= 0 for value in differences) / samples
    return {
        "metric": "complete_gold_recall_at_10" if complete else "object_recall_at_10",
        "difference": sum(adaptive) / n - sum(initial) / n,
        "paired_bootstrap_samples": samples,
        "paired_bootstrap_95_ci": [differences[int(0.025 * samples)], differences[int(0.975 * samples)]],
        "paired_bootstrap_two_sided_p": min(1.0, 2.0 * min(nonpositive, nonnegative)),
        "initial_only": initial_only,
        "adaptive_only": adaptive_only,
        "mcnemar_exact_two_sided_p": mcnemar_p,
    }


def metrics(rows: list[dict], threshold: float) -> dict:
    decisions = [(row, float(row["sufficiency_score"]) < threshold) for row in rows]
    sufficient = [(row, abstain) for row, abstain in decisions if row["context_sufficient"]]
    insufficient = [(row, abstain) for row, abstain in decisions if not row["context_sufficient"]]
    answerable = [(row, abstain) for row, abstain in decisions if row["is_answerable"]]
    unanswerable = [(row, abstain) for row, abstain in decisions if not row["is_answerable"]]
    correct = sum((not abstain) if row["context_sufficient"] else abstain for row, abstain in decisions)
    return {
        "threshold": threshold,
        "decision_accuracy": correct / len(decisions),
        "sufficient_context_coverage": sum(not abstain for _, abstain in sufficient) / len(sufficient) if sufficient else 0.0,
        "insufficient_context_abstention": sum(abstain for _, abstain in insufficient) / len(insufficient) if insufficient else 0.0,
        "answerable_abstention_rate": sum(abstain for _, abstain in answerable) / len(answerable),
        "unanswerable_abstention_rate": sum(abstain for _, abstain in unanswerable) / len(unanswerable),
        "false_abstention_on_sufficient": sum(abstain for _, abstain in sufficient) / len(sufficient) if sufficient else 0.0,
        "answered_rate": sum(not abstain for _, abstain in decisions) / len(decisions),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--folds", type=Path, default=DEFAULT_FOLDS)
    parser.add_argument("--recovery", type=Path, default=DEFAULT_RECOVERY)
    parser.add_argument("--curve", type=Path, default=DEFAULT_CURVE)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()

    module = load_adaptive_module()
    rows = load_jsonl(args.input)
    folds = json.loads(args.folds.read_text(encoding="utf-8"))["folds"]
    for row in rows:
        row["context_sufficient"] = complete_gold(row)
        row["sufficiency_score"] = sufficiency_score(module, row)

    thresholds = [round(value / 100, 2) for value in range(0, 101, 5)]
    full_curve = [metrics(rows, threshold) for threshold in thresholds]
    args.curve.parent.mkdir(parents=True, exist_ok=True)
    with args.curve.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(full_curve[0]))
        writer.writeheader()
        writer.writerows(full_curve)

    heldout_rows = []
    fold_results = []
    for fold in folds:
        test_years = set(fold["test_years"])
        train = [row for row in rows if int(row["report_year"]) not in test_years]
        test = [row for row in rows if int(row["report_year"]) in test_years]
        train_curve = [metrics(train, threshold) for threshold in thresholds]
        best = max(train_curve, key=lambda row: (row["decision_accuracy"], -row["false_abstention_on_sufficient"], -row["threshold"]))
        test_metrics = metrics(test, best["threshold"])
        fold_results.append({"fold_id": fold["fold_id"], "test_years": fold["test_years"], "selected_threshold": best["threshold"], **test_metrics})
        for row in test:
            heldout_rows.append((row, row["sufficiency_score"] < best["threshold"]))

    sufficient = [(row, abstain) for row, abstain in heldout_rows if row["context_sufficient"]]
    insufficient = [(row, abstain) for row, abstain in heldout_rows if not row["context_sufficient"]]
    answerable = [(row, abstain) for row, abstain in heldout_rows if row["is_answerable"]]
    unanswerable = [(row, abstain) for row, abstain in heldout_rows if not row["is_answerable"]]
    recovery = json.loads(args.recovery.read_text(encoding="utf-8"))
    adaptive_cost = next(row for row in recovery["comparison"] if row["method"] == "heldout_failure_aware")
    always_cost = next(row for row in recovery["comparison"] if row["method"] == "always_recover")
    summary = {
        "evaluation": "five-fold report-year-held-out threshold selection",
        "context_sufficiency_definition": "all gold evidence objects occur in the final top-10; unanswerable cases are insufficient",
        "rows": len(rows),
        "heldout": {
            "decision_accuracy": sum((not abstain) if row["context_sufficient"] else abstain for row, abstain in heldout_rows) / len(heldout_rows),
            "sufficient_contexts": len(sufficient),
            "insufficient_contexts": len(insufficient),
            "insufficient_context_abstention": sum(abstain for _, abstain in insufficient) / len(insufficient),
            "false_abstention_on_sufficient": sum(abstain for _, abstain in sufficient) / len(sufficient),
            "answerable_abstention_rate": sum(abstain for _, abstain in answerable) / len(answerable),
            "unanswerable_abstention_rate": sum(abstain for _, abstain in unanswerable) / len(unanswerable),
        },
        "folds": fold_results,
        "paired_significance": {
            "object_recall_at_10": paired_significance(rows, complete=False),
            "complete_gold_recall_at_10": paired_significance(rows, complete=True),
        },
        "cost_proxy": {
            "failure_aware_triggered": adaptive_cost["triggered"],
            "always_recover_triggered": always_cost["triggered"],
            "failure_aware_action_steps": adaptive_cost["action_steps_proxy"],
            "always_recover_action_steps": always_cost["action_steps_proxy"],
            "failure_aware_wall_seconds": adaptive_cost["wall_seconds"],
            "always_recover_wall_seconds": always_cost["wall_seconds"],
            "wall_time_is_single_run_engineering_proxy": True,
        },
        "curve": str(args.curve),
    }
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
