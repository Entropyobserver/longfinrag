#!/usr/bin/env python3
"""Evaluate learned retrieval-failure detectors on held-out report years.

The experiment uses only query and initial-retrieval features at prediction
time. Gold report/page/object annotations are used only to construct training
labels and evaluate predictions. Models are evaluated with the same five
contiguous three-year folds as the threshold detector.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_INPUT = Path("results/17_failure_aware_rag/adaptive_retrieval_topk.jsonl")
DEFAULT_FOLDS = Path("results/17_failure_aware_rag/heldout_eval/year_grouped_folds.json")
DEFAULT_PREDICTIONS = Path("results/17_failure_aware_rag/heldout_eval/learned_detector_predictions.csv")
DEFAULT_SUMMARY = Path("results/17_failure_aware_rag/heldout_eval/learned_detector_summary.json")

LABELS = ["no_failure", "wrong_report", "wrong_page", "wrong_object", "missing_hop"]
MODEL_NAMES = ["logistic", "random_forest", "extra_trees"]

STOPWORDS = {
    "a", "about", "according", "after", "an", "and", "annual", "are", "as", "at", "be", "been",
    "before", "between", "by", "did", "do", "does", "during", "for", "from", "had", "has", "have",
    "how", "in", "into", "is", "it", "its", "much", "of", "on", "or", "report", "reported", "statoil",
    "equinor", "than", "that", "the", "their", "these", "this", "to", "under", "was", "were", "what",
    "when", "which", "who", "why", "with", "year",
}


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:[.,][0-9]+)?", text.lower())
    return [token for token in tokens if len(token) > 1 and token not in STOPWORDS]


def lexical_coverage(query: str, text: str) -> float:
    query_tokens = set(tokenize(query))
    if not query_tokens:
        return 0.0
    return len(query_tokens & set(tokenize(text))) / len(query_tokens)


def object_hit(row: dict, complete: bool = False) -> bool:
    gold = set(row.get("gold_evidence_object_ids", []))
    retrieved = {item.get("object_id") for item in row.get("initial_top_k", [])[:10]}
    return gold.issubset(retrieved) if complete else bool(gold & retrieved)


def page_hit(row: dict) -> bool:
    gold_pages = set(row.get("gold_evidence_pages", []))
    gold_doc = row.get("document_id")
    return any(
        item.get("document_id") == gold_doc and item.get("page") in gold_pages
        for item in row.get("initial_top_k", [])[:10]
    )


def true_label(row: dict) -> str:
    if object_hit(row, complete=True):
        return "no_failure"
    if len(row.get("gold_evidence_object_ids", [])) > 1 and object_hit(row):
        return "missing_hop"
    if page_hit(row):
        return "wrong_object"
    if any(item.get("document_id") == row.get("document_id") for item in row.get("initial_top_k", [])[:10]):
        return "wrong_page"
    return "wrong_report"


def entropy(values: list[object]) -> float:
    counts = Counter(value for value in values if value is not None)
    total = sum(counts.values())
    if total <= 1:
        return 0.0
    return -sum((count / total) * math.log(count / total) for count in counts.values())


def numeric_tokens(text: str) -> set[str]:
    return set(re.findall(r"\b\d+(?:[.,]\d+)?%?\b", text.lower()))


def safe_stats(values: list[float], prefix: str) -> dict[str, float]:
    if not values:
        return {f"{prefix}_max": 0.0, f"{prefix}_mean": 0.0, f"{prefix}_std": 0.0}
    return {
        f"{prefix}_max": max(values),
        f"{prefix}_mean": mean(values),
        f"{prefix}_std": pstdev(values) if len(values) > 1 else 0.0,
    }


def features(row: dict) -> dict[str, float | str | bool]:
    question = row.get("question", "")
    detection = row.get("detection", {})
    top = row.get("initial_top_k", [])[:10]
    top5 = top[:5]
    requirements = detection.get("requirements", [question])
    requirement_coverages = [float(value) for value in detection.get("requirement_coverages_initial", [])]
    reports = [item.get("document_id") for item in top]
    pages = [(item.get("document_id"), item.get("page")) for item in top]
    scores = [float(item.get("score", 0.0)) for item in top]
    lexical = [lexical_coverage(question, item.get("text", "")) for item in top5]
    query_numbers = numeric_tokens(question)
    numeric_coverages = []
    for item in top5:
        if query_numbers:
            numeric_coverages.append(len(query_numbers & numeric_tokens(item.get("text", ""))) / len(query_numbers))
        else:
            numeric_coverages.append(0.0)

    source_counts = Counter()
    object_types = Counter()
    for item in top:
        source_ranks = item.get("source_ranks", {})
        if "bm25" in source_ranks and "bge_m3" in source_ranks:
            source_counts["both"] += 1
        elif "bm25" in source_ranks:
            source_counts["bm25_only"] += 1
        elif "bge_m3" in source_ranks:
            source_counts["bge_only"] += 1
        object_types[str(item.get("object_type") or "unknown")] += 1

    report_counts = Counter(reports)
    page_counts = Counter(pages)
    top_report_count = max(report_counts.values(), default=0)
    top_page_count = max(page_counts.values(), default=0)
    explicit_years = detection.get("explicit_report_years", [])
    matching_year_results = 0
    if len(explicit_years) == 1:
        matching_year_results = sum(int(item.get("report_year") == explicit_years[0]) for item in top)

    result: dict[str, float | str | bool] = {
        "question_type": str(row.get("question_type") or "unknown"),
        "query_token_count": float(len(tokenize(question))),
        "query_numeric_count": float(len(query_numbers)),
        "requirement_count": float(len(requirements)),
        "requirement_coverage_min": min(requirement_coverages, default=0.0),
        "requirement_coverage_mean": mean(requirement_coverages) if requirement_coverages else 0.0,
        "requirement_coverage_gap": (
            max(requirement_coverages) - min(requirement_coverages) if requirement_coverages else 0.0
        ),
        "report_concentration": float(detection.get("report_concentration", 0.0)),
        "page_concentration": float(detection.get("page_concentration", 0.0)),
        "object_coverage": float(detection.get("object_coverage", 0.0)),
        "top_report_agreement": bool(detection.get("top_report_agreement", False)),
        "explicit_year_count": float(len(explicit_years)),
        "explicit_year_mismatch": bool(detection.get("explicit_year_mismatch", False)),
        "explicit_year_top10_share": matching_year_results / len(top) if top else 0.0,
        "unique_report_count": float(len(report_counts)),
        "unique_page_count": float(len(page_counts)),
        "top_report_result_share": top_report_count / len(top) if top else 0.0,
        "top_page_result_share": top_page_count / len(top) if top else 0.0,
        "report_entropy": entropy(reports),
        "page_entropy": entropy(pages),
        "score_top1": scores[0] if scores else 0.0,
        "score_margin_1_2": scores[0] - scores[1] if len(scores) > 1 else 0.0,
        "source_both_share": source_counts["both"] / len(top) if top else 0.0,
        "source_bm25_only_share": source_counts["bm25_only"] / len(top) if top else 0.0,
        "source_bge_only_share": source_counts["bge_only"] / len(top) if top else 0.0,
        "table_share": object_types["table"] / len(top) if top else 0.0,
        "paragraph_share": object_types["paragraph"] / len(top) if top else 0.0,
        "heading_share": object_types["heading"] / len(top) if top else 0.0,
    }
    result.update(safe_stats(scores, "score"))
    result.update(safe_stats(lexical, "lexical"))
    result.update(safe_stats(numeric_coverages, "numeric_coverage"))
    return result


def estimator(name: str, seed: int) -> Pipeline:
    if name == "logistic":
        model = LogisticRegression(max_iter=4000, class_weight="balanced", C=1.0, random_state=seed)
        return Pipeline([
            ("vectorizer", DictVectorizer(sparse=True)),
            ("scale", StandardScaler(with_mean=False)),
            ("model", model),
        ])
    if name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=3,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
        return Pipeline([("vectorizer", DictVectorizer(sparse=False)), ("model", model)])
    if name == "extra_trees":
        model = ExtraTreesClassifier(
            n_estimators=500,
            min_samples_leaf=3,
            max_features="sqrt",
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
        return Pipeline([("vectorizer", DictVectorizer(sparse=False)), ("model", model)])
    raise ValueError(f"Unknown model: {name}")


def metrics(gold: list[str], predicted: list[str]) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, predicted, labels=LABELS, zero_division=0
    )
    gold_binary = [label != "no_failure" for label in gold]
    pred_binary = [label != "no_failure" for label in predicted]
    return {
        "accuracy": accuracy_score(gold, predicted),
        "macro_f1": f1_score(gold, predicted, labels=LABELS, average="macro", zero_division=0),
        "failure_binary_f1": f1_score(gold_binary, pred_binary, zero_division=0),
        "failure_trigger_rate": sum(pred_binary) / len(pred_binary),
        "per_class": {
            label: {
                "precision": float(precision[idx]),
                "recall": float(recall[idx]),
                "f1": float(f1[idx]),
                "support": int(support[idx]),
            }
            for idx, label in enumerate(LABELS)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--folds", type=Path, default=DEFAULT_FOLDS)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()

    rows = load_jsonl(args.input)
    fold_payload = json.loads(args.folds.read_text(encoding="utf-8"))
    answerable = [row for row in rows if row.get("is_answerable")]
    unanswerable = [row for row in rows if not row.get("is_answerable")]
    feature_cache = {row["question_id"]: features(row) for row in rows}
    label_cache = {row["question_id"]: true_label(row) for row in answerable}

    prediction_rows = []
    fold_reports: dict[str, list[dict]] = defaultdict(list)
    for fold in fold_payload["folds"]:
        fold_id = int(fold["fold_id"])
        test_years = set(int(year) for year in fold["test_years"])
        train = [row for row in answerable if int(row["report_year"]) not in test_years]
        test = [row for row in answerable if int(row["report_year"]) in test_years]
        test_unanswerable = [row for row in unanswerable if int(row["report_year"]) in test_years]
        x_train = [feature_cache[row["question_id"]] for row in train]
        x_test = [feature_cache[row["question_id"]] for row in test]
        x_unanswerable = [feature_cache[row["question_id"]] for row in test_unanswerable]
        y_train = [label_cache[row["question_id"]] for row in train]
        y_test = [label_cache[row["question_id"]] for row in test]

        for model_idx, model_name in enumerate(MODEL_NAMES):
            seed = 2026 + 100 * fold_id + model_idx

            direct = estimator(model_name, seed)
            direct.fit(x_train, y_train)
            direct_test = list(direct.predict(x_test))
            direct_unanswerable = list(direct.predict(x_unanswerable)) if x_unanswerable else []
            fold_reports[f"direct_{model_name}"].append({
                "fold_id": fold_id,
                "test_years": sorted(test_years),
                **metrics(y_test, direct_test),
            })

            binary = estimator(model_name, seed)
            y_train_binary = ["failure" if label != "no_failure" else "no_failure" for label in y_train]
            binary.fit(x_train, y_train_binary)
            type_model = estimator(model_name, seed + 50)
            failure_train_indices = [idx for idx, label in enumerate(y_train) if label != "no_failure"]
            type_model.fit(
                [x_train[idx] for idx in failure_train_indices],
                [y_train[idx] for idx in failure_train_indices],
            )

            def two_stage_predict(x_values: list[dict]) -> list[str]:
                if not x_values:
                    return []
                binary_pred = list(binary.predict(x_values))
                failure_indices = [idx for idx, label in enumerate(binary_pred) if label == "failure"]
                result = ["no_failure"] * len(x_values)
                if failure_indices:
                    failure_types = type_model.predict([x_values[idx] for idx in failure_indices])
                    for idx, label in zip(failure_indices, failure_types):
                        result[idx] = str(label)
                return result

            staged_test = two_stage_predict(x_test)
            staged_unanswerable = two_stage_predict(x_unanswerable)
            fold_reports[f"two_stage_{model_name}"].append({
                "fold_id": fold_id,
                "test_years": sorted(test_years),
                **metrics(y_test, staged_test),
            })

            for strategy, test_predictions, unanswerable_predictions in (
                (f"direct_{model_name}", direct_test, direct_unanswerable),
                (f"two_stage_{model_name}", staged_test, staged_unanswerable),
            ):
                for row, prediction in zip(test, test_predictions):
                    prediction_rows.append({
                        "strategy": strategy,
                        "question_id": row["question_id"],
                        "report_year": row["report_year"],
                        "question_type": row["question_type"],
                        "is_answerable": True,
                        "fold_id": fold_id,
                        "true_failure": label_cache[row["question_id"]],
                        "predicted_failure": prediction,
                    })
                for row, prediction in zip(test_unanswerable, unanswerable_predictions):
                    prediction_rows.append({
                        "strategy": strategy,
                        "question_id": row["question_id"],
                        "report_year": row["report_year"],
                        "question_type": row["question_type"],
                        "is_answerable": False,
                        "fold_id": fold_id,
                        "true_failure": "unanswerable",
                        "predicted_failure": prediction,
                    })

    summaries = {}
    for strategy in sorted({row["strategy"] for row in prediction_rows}):
        selected = [row for row in prediction_rows if row["strategy"] == strategy and row["is_answerable"]]
        gold = [row["true_failure"] for row in selected]
        predicted = [row["predicted_failure"] for row in selected]
        all_selected = [row for row in prediction_rows if row["strategy"] == strategy]
        summaries[strategy] = {
            **metrics(gold, predicted),
            "answerable_predictions": len(selected),
            "all_question_triggers": sum(row["predicted_failure"] != "no_failure" for row in all_selected),
            "folds": fold_reports[strategy],
        }

    ranking = sorted(
        (
            {
                "strategy": strategy,
                "macro_f1": report["macro_f1"],
                "failure_binary_f1": report["failure_binary_f1"],
                "accuracy": report["accuracy"],
                "answerable_trigger_rate": report["failure_trigger_rate"],
                "all_question_triggers": report["all_question_triggers"],
            }
            for strategy, report in summaries.items()
        ),
        key=lambda row: (-row["macro_f1"], -row["failure_binary_f1"], row["strategy"]),
    )

    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    with args.predictions.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(sorted(prediction_rows, key=lambda row: (row["strategy"], row["question_id"])))

    payload = {
        "evaluation": "five contiguous three-year held-out folds",
        "runtime_features_use_gold": False,
        "answerable_questions": len(answerable),
        "all_questions": len(rows),
        "models": MODEL_NAMES,
        "ranking": ranking,
        "strategies": summaries,
        "predictions": str(args.predictions),
    }
    args.summary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"ranking": ranking, "summary": str(args.summary), "predictions": str(args.predictions)}, indent=2))


if __name__ == "__main__":
    main()
