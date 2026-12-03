#!/usr/bin/env python3
"""Tune simple failure-risk thresholds out of fold and evaluate held-out years."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import Counter
from pathlib import Path


DEFAULT_INPUT = Path("results/17_failure_aware_rag/adaptive_retrieval_topk.jsonl")
DEFAULT_FOLDS = Path("results/17_failure_aware_rag/heldout_eval/year_grouped_folds.json")
DEFAULT_PREDICTIONS = Path("results/17_failure_aware_rag/heldout_eval/failure_detector_predictions.csv")
DEFAULT_SUMMARY = Path("results/17_failure_aware_rag/heldout_eval/failure_detector_summary.json")

LABELS = ["no_failure", "wrong_report", "wrong_page", "wrong_object", "missing_hop"]
GRID = {
    "report": [0.20, 0.24, 0.28, 0.32, 0.36],
    "page": [0.14, 0.18, 0.22, 0.26, 0.30],
    "object": [0.30, 0.36, 0.42, 0.48, 0.54],
    "hop": [0.30, 0.35, 0.40, 0.45, 0.50],
}


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def object_hit(row: dict, all_hop: bool = False) -> bool:
    gold = set(row.get("gold_evidence_object_ids", []))
    retrieved = {item["object_id"] for item in row.get("initial_top_k", [])[:10]}
    return gold.issubset(retrieved) if all_hop else bool(gold & retrieved)


def page_hit(row: dict) -> bool:
    gold_pages = set(row.get("gold_evidence_pages", []))
    gold_doc = row.get("document_id")
    return any(
        item.get("document_id") == gold_doc and item.get("page") in gold_pages
        for item in row.get("initial_top_k", [])[:10]
    )


def true_label(row: dict) -> str:
    if object_hit(row, all_hop=True):
        return "no_failure"
    if len(row.get("gold_evidence_object_ids", [])) > 1 and object_hit(row):
        return "missing_hop"
    if page_hit(row):
        return "wrong_object"
    if any(item.get("document_id") == row.get("document_id") for item in row.get("initial_top_k", [])[:10]):
        return "wrong_page"
    return "wrong_report"


def predict(row: dict, thresholds: dict[str, float]) -> str:
    detection = row["detection"]
    requirements = detection.get("requirements", [])
    requirement_coverages = detection.get("requirement_coverages_initial", [])
    missing_hop = len(requirements) > 1 and requirement_coverages and min(requirement_coverages) < thresholds["hop"]
    report_risk = detection.get("explicit_year_mismatch", False) or (
        not detection.get("explicit_report_years")
        and not detection.get("top_report_agreement", False)
        and float(detection.get("report_concentration", 0.0)) < thresholds["report"]
    )
    if missing_hop:
        return "missing_hop"
    if report_risk:
        return "wrong_report"
    if (
        float(detection.get("page_concentration", 0.0)) < thresholds["page"]
        and float(detection.get("object_coverage", 0.0)) < 0.55
    ):
        return "wrong_page"
    if float(detection.get("object_coverage", 0.0)) < thresholds["object"]:
        return "wrong_object"
    return "no_failure"


def class_metrics(gold: list[str], predicted: list[str]) -> dict:
    per_class = {}
    for label in LABELS:
        tp = sum(g == label and p == label for g, p in zip(gold, predicted))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"support": sum(g == label for g in gold), "precision": precision, "recall": recall, "f1": f1}
    return {
        "accuracy": sum(g == p for g, p in zip(gold, predicted)) / len(gold),
        "macro_f1": sum(per_class[label]["f1"] for label in LABELS) / len(LABELS),
        "per_class": per_class,
    }


def tune(rows: list[dict]) -> tuple[dict[str, float], float]:
    gold = [true_label(row) for row in rows]
    best_thresholds = None
    best_score = -1.0
    for values in itertools.product(GRID["report"], GRID["page"], GRID["object"], GRID["hop"]):
        thresholds = dict(zip(("report", "page", "object", "hop"), values))
        score = class_metrics(gold, [predict(row, thresholds) for row in rows])["macro_f1"]
        if score > best_score:
            best_score = score
            best_thresholds = thresholds
    assert best_thresholds is not None
    return best_thresholds, best_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--folds", type=Path, default=DEFAULT_FOLDS)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()

    rows = load_jsonl(args.input)
    fold_payload = json.loads(args.folds.read_text(encoding="utf-8"))
    fold_for_year = {year: fold["fold_id"] for fold in fold_payload["folds"] for year in fold["test_years"]}
    answerable = [row for row in rows if row.get("is_answerable")]
    predictions = []
    fold_summaries = []
    thresholds_by_fold = {}

    for fold in fold_payload["folds"]:
        test_years = set(fold["test_years"])
        train = [row for row in answerable if int(row["report_year"]) not in test_years]
        test = [row for row in answerable if int(row["report_year"]) in test_years]
        thresholds, train_macro_f1 = tune(train)
        thresholds_by_fold[str(fold["fold_id"])] = thresholds
        gold = [true_label(row) for row in test]
        predicted = [predict(row, thresholds) for row in test]
        metrics = class_metrics(gold, predicted)
        fold_summaries.append({"fold_id": fold["fold_id"], "test_years": fold["test_years"], "train_macro_f1": train_macro_f1, "thresholds": thresholds, **metrics})
        for row, gold_label, predicted_label in zip(test, gold, predicted):
            detection = row["detection"]
            predictions.append({
                "question_id": row["question_id"],
                "report_year": row["report_year"],
                "question_type": row["question_type"],
                "is_answerable": True,
                "fold_id": fold["fold_id"],
                "true_failure": gold_label,
                "predicted_failure": predicted_label,
                "report_concentration": detection.get("report_concentration"),
                "page_concentration": detection.get("page_concentration"),
                "object_coverage": detection.get("object_coverage"),
            })

    for row in rows:
        if row.get("is_answerable"):
            continue
        fold_id = fold_for_year[int(row["report_year"])]
        predicted_label = predict(row, thresholds_by_fold[str(fold_id)])
        predictions.append({
            "question_id": row["question_id"], "report_year": row["report_year"],
            "question_type": row["question_type"], "is_answerable": False,
            "fold_id": fold_id, "true_failure": "unanswerable", "predicted_failure": predicted_label,
            "report_concentration": row["detection"].get("report_concentration"),
            "page_concentration": row["detection"].get("page_concentration"),
            "object_coverage": row["detection"].get("object_coverage"),
        })

    predictions.sort(key=lambda row: row["question_id"])
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    with args.predictions.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)

    answerable_predictions = [row for row in predictions if row["is_answerable"]]
    gold = [row["true_failure"] for row in answerable_predictions]
    predicted = [row["predicted_failure"] for row in answerable_predictions]
    confusion = {label: dict.fromkeys(LABELS, 0) for label in LABELS}
    for gold_label, predicted_label in zip(gold, predicted):
        confusion[gold_label][predicted_label] += 1
    summary = {
        "evaluation": "five-fold contiguous report-year held-out evaluation",
        "answerable_questions": len(answerable_predictions),
        "gold_used_by_runtime_detector": False,
        "overall": class_metrics(gold, predicted),
        "true_label_counts": dict(sorted(Counter(gold).items())),
        "predicted_label_counts": dict(sorted(Counter(predicted).items())),
        "confusion_matrix_gold_rows": confusion,
        "folds": fold_summaries,
        "predictions": str(args.predictions),
    }
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
