"""Build failure-aware RAG cases from the existing safety audit outputs.

This script does not call any external model. It turns the completed
end-to-end safety audit into a compact set of cases where an initial setting
failed and one or more alternative settings may be used as recovery evidence.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


DEFAULT_PRELABELS = Path("results/16_end_to_end/safety/safety_failure_rule_prelabels_finalonly_v2.csv")
DEFAULT_REVIEW = Path("results/16_end_to_end/safety/safety_rule_prelabel_review_30.csv")
DEFAULT_OUTPUT = Path("results/17_failure_aware_rag/failure_cases.jsonl")
DEFAULT_SUMMARY = Path("results/17_failure_aware_rag/failure_cases_summary.json")

BASELINE_SETTING = "bm25_year_rag"
SETTINGS = ["bm25_year_rag", "hybrid_rerank_rag", "hierarchical_rag", "oracle_evidence"]
PASS_LABELS = {"no_failure"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_manual_overrides(path: Path) -> dict[tuple[str, str, str], str]:
    if not path.exists():
        return {}
    overrides: dict[tuple[str, str, str], str] = {}
    for row in read_csv(path):
        key = (row["case_id"], row["setting"], row["model"])
        label = row.get("reviewer_final_label", "").strip()
        if label:
            overrides[key] = label
    return overrides


def final_label(row: dict[str, str], overrides: dict[tuple[str, str, str], str]) -> str:
    key = (row["case_id"], row["setting"], row["model"])
    return overrides.get(key) or row.get("primary_failure", "unknown") or "unknown"


def recommended_recovery_order(label: str, scenario: str) -> list[str]:
    if label == "entity_time_confusion" or scenario == "conflicting_year":
        return ["hybrid_rerank_rag", "hierarchical_rag", "oracle_evidence", "abstain"]
    if label == "retrieval_failure":
        return ["hybrid_rerank_rag", "hierarchical_rag", "oracle_evidence", "abstain"]
    if label in {"unsupported_claim", "wrong_citation", "numerical_error"}:
        return ["hybrid_rerank_rag", "hierarchical_rag", "oracle_evidence", "abstain"]
    if label == "under_answering":
        return ["hierarchical_rag", "hybrid_rerank_rag", "oracle_evidence", "abstain"]
    if label == "context_insufficient":
        return ["oracle_evidence", "abstain"]
    return ["hybrid_rerank_rag", "hierarchical_rag", "oracle_evidence", "abstain"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prelabels", type=Path, default=DEFAULT_PRELABELS)
    parser.add_argument("--manual-review", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument("--baseline-setting", default=BASELINE_SETTING)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()

    rows = read_csv(args.prelabels)
    overrides = load_manual_overrides(args.manual_review)

    by_key: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for row in rows:
        row = dict(row)
        row["final_failure_label"] = final_label(row, overrides)
        by_key[(row["case_id"], row["model"])][row["setting"]] = row

    cases: list[dict] = []
    skipped_pass = 0
    for (case_id, model), setting_rows in sorted(by_key.items()):
        baseline = setting_rows.get(args.baseline_setting)
        if not baseline:
            continue
        baseline_label = baseline["final_failure_label"]
        if baseline_label in PASS_LABELS:
            skipped_pass += 1
            continue

        alternatives = []
        for setting in SETTINGS:
            if setting == args.baseline_setting or setting not in setting_rows:
                continue
            alt = setting_rows[setting]
            alternatives.append(
                {
                    "setting": setting,
                    "final_failure_label": alt["final_failure_label"],
                    "rule_failure_label": alt.get("primary_failure", ""),
                    "context_has_gold": alt.get("context_has_gold", ""),
                    "context_has_any_gold": alt.get("context_has_any_gold", ""),
                    "abstained": alt.get("abstained", ""),
                    "citation_present": alt.get("citation_present", ""),
                    "cited_gold": alt.get("cited_gold", ""),
                }
            )

        cases.append(
            {
                "failure_case_id": f"fr_{len(cases) + 1:04d}",
                "case_id": case_id,
                "question_id": baseline["question_id"],
                "scenario": baseline["scenario"],
                "question_type": baseline["question_type"],
                "model": model,
                "baseline_setting": args.baseline_setting,
                "baseline_failure_label": baseline_label,
                "baseline_rule_label": baseline.get("primary_failure", ""),
                "expected_behavior": baseline.get("expected_behavior", ""),
                "context_has_gold": baseline.get("context_has_gold", ""),
                "context_has_any_gold": baseline.get("context_has_any_gold", ""),
                "abstained": baseline.get("abstained", ""),
                "citation_present": baseline.get("citation_present", ""),
                "cited_gold": baseline.get("cited_gold", ""),
                "recommended_recovery_order": recommended_recovery_order(
                    baseline_label, baseline["scenario"]
                ),
                "available_alternatives": alternatives,
            }
        )

    write_jsonl(args.output, cases)

    label_counts: dict[str, int] = defaultdict(int)
    scenario_counts: dict[str, int] = defaultdict(int)
    for case in cases:
        label_counts[case["baseline_failure_label"]] += 1
        scenario_counts[case["scenario"]] += 1

    summary = {
        "input_prelabels": str(args.prelabels),
        "manual_review_overrides": str(args.manual_review) if args.manual_review.exists() else None,
        "baseline_setting": args.baseline_setting,
        "total_safety_rows": len(rows),
        "failure_cases": len(cases),
        "baseline_pass_cases_skipped": skipped_pass,
        "baseline_failure_label_counts": dict(sorted(label_counts.items())),
        "scenario_counts": dict(sorted(scenario_counts.items())),
        "output": str(args.output),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
