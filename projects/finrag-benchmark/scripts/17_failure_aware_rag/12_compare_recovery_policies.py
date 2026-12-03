#!/usr/bin/env python3
"""Compare initial, always, random, held-out adaptive, and oracle-label recovery."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import time
from collections import Counter
from pathlib import Path


DEFAULT_INPUT = Path("results/17_failure_aware_rag/adaptive_retrieval_topk.jsonl")
DEFAULT_CORPUS = Path("results/02_eval_corpus/eval_corpus.jsonl")
DEFAULT_PREDICTIONS = Path("results/17_failure_aware_rag/heldout_eval/failure_detector_predictions.csv")
DEFAULT_RESULTS = Path("results/17_failure_aware_rag/heldout_eval/recovery_policy_results.csv")
DEFAULT_SUMMARY = Path("results/17_failure_aware_rag/heldout_eval/recovery_policy_summary.json")
DEFAULT_TOPK = Path("results/17_failure_aware_rag/heldout_eval/adaptive_policy_topk.jsonl")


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


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def object_hit(row: dict, results: list[dict], k: int = 10, complete: bool = False) -> bool:
    gold = set(row.get("gold_evidence_object_ids", []))
    retrieved = {item["object_id"] for item in results[:k]}
    return gold.issubset(retrieved) if complete else bool(gold & retrieved)


def page_hit(row: dict, results: list[dict], k: int = 10, complete: bool = False) -> bool:
    gold_pages = set(row.get("gold_evidence_pages", []))
    retrieved = {
        item.get("page") for item in results[:k]
        if item.get("document_id") == row.get("document_id")
    }
    return gold_pages.issubset(retrieved) if complete else bool(gold_pages & retrieved)


def reciprocal_rank(row: dict, results: list[dict]) -> float:
    gold = set(row.get("gold_evidence_object_ids", []))
    for rank, item in enumerate(results, start=1):
        if item["object_id"] in gold:
            return 1.0 / rank
    return 0.0


def true_failure(row: dict) -> str:
    initial = row["initial_top_k"]
    if object_hit(row, initial, complete=True):
        return "no_failure"
    if len(row.get("gold_evidence_object_ids", [])) > 1 and object_hit(row, initial):
        return "missing_hop"
    if page_hit(row, initial):
        return "wrong_object"
    if any(item.get("document_id") == row.get("document_id") for item in initial[:10]):
        return "wrong_page"
    return "wrong_report"


def risk_for_label(label: str) -> list[str]:
    return [] if label == "no_failure" else [f"{label}_risk"]


def recover(module, row: dict, label: str, objects_by_page: dict, pages_by_report: dict) -> tuple[list[dict], list[str]]:
    if label == "no_failure":
        return row["initial_top_k"], ["accept_initial"]
    detection = dict(row["detection"])
    detection["predicted_risks"] = risk_for_label(label)
    return module.apply_recovery(
        row["question"], row["initial_top_k"], detection, objects_by_page, pages_by_report
    )


def evaluate(rows: list[dict], finals: dict[str, tuple[list[dict], list[str]]], method: str, elapsed: float) -> dict:
    answerable = [row for row in rows if row.get("is_answerable")]
    multihop = [row for row in answerable if len(row.get("gold_evidence_object_ids", [])) > 1]
    initial_complete = {row["question_id"]: object_hit(row, row["initial_top_k"], complete=True) for row in answerable}
    final_complete = {
        row["question_id"]: object_hit(row, finals[row["question_id"]][0], complete=True)
        for row in answerable
    }
    triggered = sum(finals[row["question_id"]][1] != ["accept_initial"] for row in rows)
    action_steps = sum(max(0, len(finals[row["question_id"]][1]) - 1) for row in rows)
    return {
        "method": method,
        "n": len(answerable),
        "object_recall_at_1": sum(object_hit(row, finals[row["question_id"]][0], 1) for row in answerable) / len(answerable),
        "object_recall_at_10": sum(object_hit(row, finals[row["question_id"]][0]) for row in answerable) / len(answerable),
        "complete_gold_recall_at_10": sum(final_complete.values()) / len(answerable),
        "page_recall_at_10": sum(page_hit(row, finals[row["question_id"]][0]) for row in answerable) / len(answerable),
        "mrr": sum(reciprocal_rank(row, finals[row["question_id"]][0]) for row in answerable) / len(answerable),
        "multihop_all_object_recall_at_10": sum(
            object_hit(row, finals[row["question_id"]][0], complete=True) for row in multihop
        ) / len(multihop),
        "triggered": triggered,
        "trigger_rate": triggered / len(rows),
        "recovered": sum(not initial_complete[qid] and final_complete[qid] for qid in initial_complete),
        "harmed": sum(initial_complete[qid] and not final_complete[qid] for qid in initial_complete),
        "net_complete_gold_change": sum(final_complete.values()) - sum(initial_complete.values()),
        "action_steps_proxy": action_steps,
        "wall_seconds": elapsed,
        "mean_wall_ms_per_question": elapsed * 1000 / len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--topk", type=Path, default=DEFAULT_TOPK)
    parser.add_argument("--random-seeds", type=int, default=5)
    args = parser.parse_args()

    module = load_adaptive_module()
    rows = load_jsonl(args.input)
    corpus = load_jsonl(args.corpus)
    objects_by_page, pages_by_report, _ = module.build_corpus_indexes(corpus)
    with args.predictions.open("r", encoding="utf-8-sig", newline="") as handle:
        predictions = {row["question_id"]: row["predicted_failure"] for row in csv.DictReader(handle)}

    policy_metrics = []
    initial_finals = {row["question_id"]: (row["initial_top_k"], ["accept_initial"]) for row in rows}
    policy_metrics.append(evaluate(rows, initial_finals, "initial_unrestricted_rrf", 0.0))

    start = time.perf_counter()
    adaptive_finals = {
        row["question_id"]: recover(module, row, predictions[row["question_id"]], objects_by_page, pages_by_report)
        for row in rows
    }
    adaptive_elapsed = time.perf_counter() - start
    policy_metrics.append(evaluate(rows, adaptive_finals, "heldout_failure_aware", adaptive_elapsed))

    start = time.perf_counter()
    always_finals = {}
    for row in rows:
        label = "missing_hop" if len(row["detection"].get("requirements", [])) > 1 else "wrong_report"
        always_finals[row["question_id"]] = recover(module, row, label, objects_by_page, pages_by_report)
    policy_metrics.append(evaluate(rows, always_finals, "always_recover", time.perf_counter() - start))

    start = time.perf_counter()
    oracle_finals = {}
    for row in rows:
        label = true_failure(row) if row.get("is_answerable") else "no_failure"
        oracle_finals[row["question_id"]] = recover(module, row, label, objects_by_page, pages_by_report)
    policy_metrics.append(evaluate(rows, oracle_finals, "oracle_failure_label_policy", time.perf_counter() - start))

    answerable_ids = [row["question_id"] for row in rows if row.get("is_answerable")]
    adaptive_labels = [predictions[qid] for qid in answerable_ids if predictions[qid] != "no_failure"]
    random_metrics = []
    for seed in range(args.random_seeds):
        rng = random.Random(2026 + seed)
        selected = rng.sample(answerable_ids, len(adaptive_labels))
        labels = list(adaptive_labels)
        rng.shuffle(labels)
        assigned = dict(zip(selected, labels))
        start = time.perf_counter()
        finals = {}
        for row in rows:
            label = assigned.get(row["question_id"], "no_failure")
            finals[row["question_id"]] = recover(module, row, label, objects_by_page, pages_by_report)
        random_metrics.append(evaluate(rows, finals, f"random_matched_seed_{seed}", time.perf_counter() - start))

    random_mean = {"method": "random_matched_mean", "seeds": args.random_seeds}
    numeric_keys = [key for key, value in random_metrics[0].items() if key not in {"method", "n"} and isinstance(value, (int, float))]
    random_mean["n"] = random_metrics[0]["n"]
    for key in numeric_keys:
        random_mean[key] = sum(row[key] for row in random_metrics) / len(random_metrics)
    policy_metrics.append(random_mean)

    adaptive_output = []
    for row in rows:
        final, actions = adaptive_finals[row["question_id"]]
        adaptive_output.append({
            "question_id": row["question_id"], "question": row["question"],
            "question_type": row["question_type"], "report_year": row["report_year"],
            "is_answerable": row["is_answerable"], "document_id": row.get("document_id"),
            "gold_evidence_object_ids": row.get("gold_evidence_object_ids", []),
            "gold_evidence_pages": row.get("gold_evidence_pages", []),
            "predicted_failure": predictions[row["question_id"]],
            "requirements": row["detection"].get("requirements", [row["question"]]),
            "initial_top_k": row["initial_top_k"], "recovery_actions": actions, "top_k": final,
        })
    write_jsonl(args.topk, adaptive_output)

    args.results.parent.mkdir(parents=True, exist_ok=True)
    with args.results.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(policy_metrics[0]))
        writer.writeheader()
        for row in policy_metrics:
            writer.writerow({key: row.get(key) for key in writer.fieldnames})

    summary = {
        "comparison": policy_metrics,
        "random_seed_runs": random_metrics,
        "runtime_policy_uses_gold": False,
        "oracle_note": "The oracle policy uses the true failure class but not the gold report, page, or object during recovery.",
        "cost_note": "Wall time and action counts are engineering proxies measured in one local run.",
        "adaptive_topk": str(args.topk),
    }
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
