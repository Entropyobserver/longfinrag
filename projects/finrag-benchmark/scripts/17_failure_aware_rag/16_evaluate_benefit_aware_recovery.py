#!/usr/bin/env python3
"""Evaluate held-out recovery policies trained on action utility.

For every question, the script first evaluates each available recovery action.
Those counterfactual outcomes are used only as training targets. At prediction
time, models receive the query and observable initial-retrieval features plus
the candidate action. Evaluation uses five held-out report-year folds.
"""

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

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import binomtest


DEFAULT_INPUT = Path("results/17_failure_aware_rag/adaptive_retrieval_topk.jsonl")
DEFAULT_CORPUS = Path("results/02_eval_corpus/eval_corpus.jsonl")
DEFAULT_FOLDS = Path("results/17_failure_aware_rag/heldout_eval/year_grouped_folds.json")
DEFAULT_THRESHOLD = Path("results/17_failure_aware_rag/heldout_eval/failure_detector_predictions.csv")
DEFAULT_CACHE = Path("results/17_failure_aware_rag/heldout_eval/recovery_action_outcomes.jsonl")
DEFAULT_PREDICTIONS = Path("results/17_failure_aware_rag/heldout_eval/benefit_aware_predictions.csv")
DEFAULT_RESULTS = Path("results/17_failure_aware_rag/heldout_eval/benefit_aware_policy_results.csv")
DEFAULT_SUMMARY = Path("results/17_failure_aware_rag/heldout_eval/benefit_aware_policy_summary.json")

ACTION_LABELS = ["wrong_report", "wrong_page", "wrong_object", "missing_hop"]
OUTCOME_LABELS = ["harm", "neutral", "benefit"]
MODEL_NAMES = ["logistic", "random_forest", "extra_trees"]
TRIGGER_BUDGET = 250
HARM_PENALTY = 1.5


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def estimator(name: str, seed: int) -> Pipeline:
    if name == "logistic":
        return Pipeline([
            ("vectorizer", DictVectorizer(sparse=True)),
            ("scale", StandardScaler(with_mean=False)),
            ("model", LogisticRegression(
                max_iter=4000,
                class_weight="balanced",
                C=1.0,
                random_state=seed,
            )),
        ])
    if name == "random_forest":
        return Pipeline([
            ("vectorizer", DictVectorizer(sparse=False)),
            ("model", RandomForestClassifier(
                n_estimators=600,
                min_samples_leaf=3,
                max_features="sqrt",
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=-1,
            )),
        ])
    if name == "extra_trees":
        return Pipeline([
            ("vectorizer", DictVectorizer(sparse=False)),
            ("model", ExtraTreesClassifier(
                n_estimators=600,
                min_samples_leaf=3,
                max_features="sqrt",
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            )),
        ])
    raise ValueError(f"Unknown model: {name}")


def overlap_count(row: dict, top_k: list[dict]) -> int:
    gold = set(row.get("gold_evidence_object_ids", []))
    retrieved = {item.get("object_id") for item in top_k[:10]}
    return len(gold & retrieved)


def outcome_label(row: dict, top_k: list[dict]) -> str:
    if not row.get("is_answerable"):
        return "neutral"
    before = overlap_count(row, row["initial_top_k"])
    after = overlap_count(row, top_k)
    if after > before:
        return "benefit"
    if after < before:
        return "harm"
    return "neutral"


def paired_binary_test(
    rows: list[dict],
    candidate: dict[str, tuple[list[dict], list[str]]],
    baseline: dict[str, tuple[list[dict], list[str]]],
    complete: bool,
    samples: int = 10_000,
) -> dict:
    answerable = [row for row in rows if row.get("is_answerable")]
    differences = []
    candidate_only = 0
    baseline_only = 0
    for row in answerable:
        gold = set(row.get("gold_evidence_object_ids", []))

        def hit(finals: dict[str, tuple[list[dict], list[str]]]) -> bool:
            retrieved = {item.get("object_id") for item in finals[row["question_id"]][0][:10]}
            return gold.issubset(retrieved) if complete else bool(gold & retrieved)

        candidate_hit = hit(candidate)
        baseline_hit = hit(baseline)
        differences.append(int(candidate_hit) - int(baseline_hit))
        candidate_only += int(candidate_hit and not baseline_hit)
        baseline_only += int(baseline_hit and not candidate_hit)

    rng = random.Random(2026 + int(complete))
    bootstrap = []
    for _ in range(samples):
        bootstrap.append(sum(rng.choice(differences) for _ in differences) / len(differences))
    bootstrap.sort()
    nonpositive = (sum(value <= 0 for value in bootstrap) + 1) / (samples + 1)
    nonnegative = (sum(value >= 0 for value in bootstrap) + 1) / (samples + 1)
    discordant = candidate_only + baseline_only
    return {
        "difference": sum(differences) / len(differences),
        "bootstrap_samples": samples,
        "bootstrap_95_ci": [bootstrap[int(0.025 * samples)], bootstrap[int(0.975 * samples)]],
        "bootstrap_two_sided_p": min(1.0, 2.0 * min(nonpositive, nonnegative)),
        "candidate_only": candidate_only,
        "baseline_only": baseline_only,
        "mcnemar_exact_two_sided_p": (
            binomtest(min(candidate_only, baseline_only), discordant, 0.5).pvalue
            if discordant else 1.0
        ),
    }


def build_counterfactual_cache(
    rows: list[dict],
    adaptive,
    comparison,
    objects_by_page: dict,
    pages_by_report: dict,
) -> list[dict]:
    cached = []
    started = time.perf_counter()
    for index, row in enumerate(rows, start=1):
        action_results = {}
        for action in ACTION_LABELS:
            top_k, steps = comparison.recover(
                adaptive, row, action, objects_by_page, pages_by_report
            )
            action_results[action] = {
                "top_k": top_k,
                "steps": steps,
                "outcome": outcome_label(row, top_k),
                "gold_overlap_before": overlap_count(row, row["initial_top_k"])
                if row.get("is_answerable") else 0,
                "gold_overlap_after": overlap_count(row, top_k)
                if row.get("is_answerable") else 0,
            }
        cached.append({
            "question_id": row["question_id"],
            "report_year": row["report_year"],
            "actions": action_results,
        })
        if index % 100 == 0 or index == len(rows):
            elapsed = time.perf_counter() - started
            print(f"counterfactuals {index}/{len(rows)} elapsed={elapsed:.1f}s", flush=True)
    return cached


def action_feature(base: dict, action: str) -> dict:
    result = dict(base)
    result["candidate_action"] = action
    return result


def class_probability(model: Pipeline, values: list[dict]) -> list[dict[str, float]]:
    probabilities = model.predict_proba(values)
    classes = list(model.classes_)
    return [
        {label: float(row[classes.index(label)]) if label in classes else 0.0 for label in OUTCOME_LABELS}
        for row in probabilities
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--folds", type=Path, default=DEFAULT_FOLDS)
    parser.add_argument("--threshold", type=Path, default=DEFAULT_THRESHOLD)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--trigger-budget", type=int, default=TRIGGER_BUDGET)
    parser.add_argument("--harm-penalty", type=float, default=HARM_PENALTY)
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    comparison = load_module(script_dir / "12_compare_recovery_policies.py", "recovery_comparison")
    learned = load_module(script_dir / "14_evaluate_learned_failure_detector.py", "learned_detector")
    adaptive = comparison.load_adaptive_module()
    rows = comparison.load_jsonl(args.input)
    row_map = {row["question_id"]: row for row in rows}
    corpus = comparison.load_jsonl(args.corpus)
    objects_by_page, pages_by_report, _ = adaptive.build_corpus_indexes(corpus)

    if args.cache.exists() and not args.rebuild_cache:
        cache_rows = comparison.load_jsonl(args.cache)
    else:
        cache_rows = build_counterfactual_cache(
            rows, adaptive, comparison, objects_by_page, pages_by_report
        )
        write_jsonl(args.cache, cache_rows)
    cache = {row["question_id"]: row["actions"] for row in cache_rows}
    if set(cache) != set(row_map):
        raise ValueError("Counterfactual cache does not match the evaluation questions")

    folds = json.loads(args.folds.read_text(encoding="utf-8"))["folds"]
    feature_cache = {qid: learned.features(row) for qid, row in row_map.items()}
    prediction_rows = []
    selected_by_strategy: dict[str, dict[str, str]] = {
        model_name: {} for model_name in MODEL_NAMES
    }

    # Allocate the global trigger budget across held-out folds with the largest
    # remainder method so fold quotas sum exactly to the requested budget.
    raw_fold_budgets = []
    for fold in folds:
        test_years = set(int(year) for year in fold["test_years"])
        fold_size = sum(int(row["report_year"]) in test_years for row in rows)
        raw = args.trigger_budget * fold_size / len(rows)
        raw_fold_budgets.append((int(fold["fold_id"]), math.floor(raw), raw - math.floor(raw)))
    remaining = args.trigger_budget - sum(base for _, base, _ in raw_fold_budgets)
    bonus_folds = {
        fold_id
        for fold_id, _, _ in sorted(raw_fold_budgets, key=lambda item: (-item[2], item[0]))[:remaining]
    }
    fold_budgets = {
        fold_id: base + int(fold_id in bonus_folds)
        for fold_id, base, _ in raw_fold_budgets
    }

    for fold in folds:
        fold_id = int(fold["fold_id"])
        test_years = set(int(year) for year in fold["test_years"])
        train_rows = [row for row in rows if int(row["report_year"]) not in test_years]
        test_rows = [row for row in rows if int(row["report_year"]) in test_years]
        train_x = []
        train_y = []
        for row in train_rows:
            qid = row["question_id"]
            for action in ACTION_LABELS:
                train_x.append(action_feature(feature_cache[qid], action))
                train_y.append(cache[qid][action]["outcome"])

        fold_budget = fold_budgets[fold_id]
        for model_index, model_name in enumerate(MODEL_NAMES):
            model = estimator(model_name, 2026 + 100 * fold_id + model_index)
            model.fit(train_x, train_y)
            candidates = []
            for row in test_rows:
                qid = row["question_id"]
                values = [action_feature(feature_cache[qid], action) for action in ACTION_LABELS]
                probabilities = class_probability(model, values)
                scored = []
                for action, probs in zip(ACTION_LABELS, probabilities):
                    score = probs["benefit"] - args.harm_penalty * probs["harm"]
                    scored.append((score, probs["benefit"], -probs["harm"], action, probs))
                best = max(scored)
                candidates.append({
                    "question_id": qid,
                    "fold_id": fold_id,
                    "best_action": best[3],
                    "utility_score": best[0],
                    "benefit_probability": best[4]["benefit"],
                    "harm_probability": best[4]["harm"],
                    "true_outcome": cache[qid][best[3]]["outcome"],
                })
            ranked = sorted(
                candidates,
                key=lambda item: (-item["utility_score"], item["question_id"]),
            )
            triggered = {item["question_id"] for item in ranked[:fold_budget]}
            for item in candidates:
                action = item["best_action"] if item["question_id"] in triggered else "no_failure"
                selected_by_strategy[model_name][item["question_id"]] = action
                prediction_rows.append({
                    "strategy": f"benefit_aware_{model_name}_budget{args.trigger_budget}",
                    **item,
                    "selected_action": action,
                    "triggered": action != "no_failure",
                })

    with args.threshold.open("r", encoding="utf-8-sig", newline="") as handle:
        threshold_predictions = {
            row["question_id"]: row["predicted_failure"] for row in csv.DictReader(handle)
        }

    initial_finals = {row["question_id"]: (row["initial_top_k"], ["accept_initial"]) for row in rows}
    finals_by_method = {"initial_unrestricted_rrf": initial_finals}
    policy_results = [comparison.evaluate(rows, initial_finals, "initial_unrestricted_rrf", 0.0)]

    threshold_finals = {
        row["question_id"]: (
            (row["initial_top_k"], ["accept_initial"])
            if threshold_predictions[row["question_id"]] == "no_failure"
            else (
                cache[row["question_id"]][threshold_predictions[row["question_id"]]]["top_k"],
                cache[row["question_id"]][threshold_predictions[row["question_id"]]]["steps"],
            )
        )
        for row in rows
    }
    finals_by_method["threshold_baseline"] = threshold_finals
    policy_results.append(comparison.evaluate(rows, threshold_finals, "threshold_baseline", 0.0))

    for model_name in MODEL_NAMES:
        selected = selected_by_strategy[model_name]
        finals = {}
        for row in rows:
            qid = row["question_id"]
            action = selected[qid]
            if action == "no_failure":
                finals[qid] = (row["initial_top_k"], ["accept_initial"])
            else:
                finals[qid] = (cache[qid][action]["top_k"], cache[qid][action]["steps"])
        method = f"benefit_aware_{model_name}_budget{args.trigger_budget}"
        finals_by_method[method] = finals
        policy_results.append(comparison.evaluate(
            rows,
            finals,
            method,
            0.0,
        ))

    # Matched random control: use the same number and distribution of actions
    # as the random-forest policy, but assign them to random questions.
    rf_actions = [
        action for action in selected_by_strategy["random_forest"].values()
        if action != "no_failure"
    ]
    random_runs = []
    all_question_ids = sorted(row_map)
    for seed_offset in range(5):
        rng = random.Random(3026 + seed_offset)
        selected_ids = rng.sample(all_question_ids, len(rf_actions))
        assigned_actions = list(rf_actions)
        rng.shuffle(assigned_actions)
        assignment = dict(zip(selected_ids, assigned_actions))
        finals = {}
        for row in rows:
            qid = row["question_id"]
            action = assignment.get(qid, "no_failure")
            if action == "no_failure":
                finals[qid] = (row["initial_top_k"], ["accept_initial"])
            else:
                finals[qid] = (cache[qid][action]["top_k"], cache[qid][action]["steps"])
        random_runs.append(comparison.evaluate(rows, finals, f"random_matched_seed_{seed_offset}", 0.0))
    random_mean = {"method": "random_matched_mean", "n": random_runs[0]["n"]}
    for key, value in random_runs[0].items():
        if key not in {"method", "n"} and isinstance(value, (int, float)):
            random_mean[key] = sum(run[key] for run in random_runs) / len(random_runs)
    policy_results.append(random_mean)

    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    with args.predictions.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(sorted(prediction_rows, key=lambda row: (row["strategy"], row["question_id"])))

    with args.results.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(policy_results[0]))
        writer.writeheader()
        writer.writerows(policy_results)

    outcome_counts = Counter(
        action["outcome"]
        for qid in cache
        for action in cache[qid].values()
    )
    significance = {}
    for model_name in MODEL_NAMES:
        method = f"benefit_aware_{model_name}_budget{args.trigger_budget}"
        significance[method] = {}
        for baseline_name in ("initial_unrestricted_rrf", "threshold_baseline"):
            significance[method][baseline_name] = {
                "object_recall_at_10": paired_binary_test(
                    rows, finals_by_method[method], finals_by_method[baseline_name], complete=False
                ),
                "complete_gold_recall_at_10": paired_binary_test(
                    rows, finals_by_method[method], finals_by_method[baseline_name], complete=True
                ),
            }
    payload = {
        "evaluation": "five contiguous three-year held-out folds",
        "policy_target": "counterfactual recovery benefit versus harm",
        "runtime_features_use_gold": False,
        "counterfactual_outcomes_used_only_for_training": True,
        "trigger_budget": args.trigger_budget,
        "harm_penalty": args.harm_penalty,
        "counterfactual_outcomes": dict(outcome_counts),
        "comparison": policy_results,
        "random_matched_runs": random_runs,
        "exploratory_unadjusted_paired_tests": significance,
        "predictions": str(args.predictions),
        "results": str(args.results),
        "cache": str(args.cache),
    }
    args.summary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "counterfactual_outcomes": dict(outcome_counts),
        "comparison": [
            {
                "method": row["method"],
                "object_r10": row["object_recall_at_10"],
                "complete_r10": row["complete_gold_recall_at_10"],
                "multihop_all_r10": row["multihop_all_object_recall_at_10"],
                "triggered": row["triggered"],
                "recovered": row["recovered"],
                "harmed": row["harmed"],
                "net": row["net_complete_gold_change"],
            }
            for row in policy_results
        ],
        "summary": str(args.summary),
    }, indent=2))


if __name__ == "__main__":
    main()
