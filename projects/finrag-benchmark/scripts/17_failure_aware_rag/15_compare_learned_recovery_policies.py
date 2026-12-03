#!/usr/bin/env python3
"""Apply learned held-out detector predictions to the recovery policy."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import time
from collections import defaultdict
from pathlib import Path


DEFAULT_INPUT = Path("results/17_failure_aware_rag/adaptive_retrieval_topk.jsonl")
DEFAULT_CORPUS = Path("results/02_eval_corpus/eval_corpus.jsonl")
DEFAULT_LEARNED = Path("results/17_failure_aware_rag/heldout_eval/learned_detector_predictions.csv")
DEFAULT_THRESHOLD = Path("results/17_failure_aware_rag/heldout_eval/failure_detector_predictions.csv")
DEFAULT_RESULTS = Path("results/17_failure_aware_rag/heldout_eval/learned_recovery_policy_results.csv")
DEFAULT_SUMMARY = Path("results/17_failure_aware_rag/heldout_eval/learned_recovery_policy_summary.json")


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_prediction_groups(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    groups: dict[str, dict[str, str]] = defaultdict(dict)
    for row in rows:
        strategy = row.get("strategy") or "threshold_baseline"
        groups[strategy][row["question_id"]] = row["predicted_failure"]
    return dict(groups)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--learned", type=Path, default=DEFAULT_LEARNED)
    parser.add_argument("--threshold", type=Path, default=DEFAULT_THRESHOLD)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    comparison = load_module(script_dir / "12_compare_recovery_policies.py", "recovery_comparison")
    adaptive = comparison.load_adaptive_module()
    rows = comparison.load_jsonl(args.input)
    corpus = comparison.load_jsonl(args.corpus)
    objects_by_page, pages_by_report, _ = adaptive.build_corpus_indexes(corpus)

    prediction_groups = load_prediction_groups(args.learned)
    prediction_groups.update(load_prediction_groups(args.threshold))

    results = []
    initial = {row["question_id"]: (row["initial_top_k"], ["accept_initial"]) for row in rows}
    results.append(comparison.evaluate(rows, initial, "initial_unrestricted_rrf", 0.0))

    for strategy, predictions in sorted(prediction_groups.items()):
        missing = [row["question_id"] for row in rows if row["question_id"] not in predictions]
        if missing:
            raise ValueError(f"{strategy} is missing {len(missing)} question predictions")
        start = time.perf_counter()
        finals = {
            row["question_id"]: comparison.recover(
                adaptive,
                row,
                predictions[row["question_id"]],
                objects_by_page,
                pages_by_report,
            )
            for row in rows
        }
        results.append(comparison.evaluate(rows, finals, strategy, time.perf_counter() - start))

    args.results.parent.mkdir(parents=True, exist_ok=True)
    with args.results.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    ranked = sorted(
        results[1:],
        key=lambda row: (
            -row["complete_gold_recall_at_10"],
            -row["object_recall_at_10"],
            row["triggered"],
        ),
    )
    payload = {
        "runtime_policy_uses_gold": False,
        "initial": results[0],
        "ranked_recovery_policies": ranked,
        "results": str(args.results),
    }
    args.summary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "ranking": [
            {
                "strategy": row["method"],
                "object_r10": row["object_recall_at_10"],
                "complete_r10": row["complete_gold_recall_at_10"],
                "multihop_all_r10": row["multihop_all_object_recall_at_10"],
                "triggers": row["triggered"],
                "recovered": row["recovered"],
                "harmed": row["harmed"],
                "net": row["net_complete_gold_change"],
            }
            for row in ranked
        ],
        "summary": str(args.summary),
    }, indent=2))


if __name__ == "__main__":
    main()
