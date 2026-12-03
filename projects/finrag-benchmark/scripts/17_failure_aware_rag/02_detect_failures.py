"""Apply a simple rule-based failure detector to failure-aware RAG cases."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


DEFAULT_INPUT = Path("results/17_failure_aware_rag/failure_cases.jsonl")
DEFAULT_OUTPUT = Path("results/17_failure_aware_rag/failure_detections.csv")
PASS_LABELS = {"no_failure"}


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def detect(case: dict) -> tuple[str, str, float, str]:
    label = case["baseline_failure_label"]
    if label in PASS_LABELS:
        return "pass", "accept", 0.95, "baseline has no detected failure"
    if label == "context_insufficient":
        return label, "oracle_or_abstain", 0.75, "supplied context is insufficient even if retrieval may contain a candidate"
    if label == "retrieval_failure":
        return label, "broaden_or_switch_retriever", 0.90, "required evidence is missing or incomplete in baseline context"
    if label == "wrong_citation":
        return label, "rerank_or_oracle_verify", 0.80, "citation does not support the generated answer"
    if label == "unsupported_claim":
        return label, "rerank_or_abstain", 0.80, "answer contains claims not supported by supplied evidence"
    if label == "numerical_error":
        return label, "oracle_verify_or_abstain", 0.85, "answer has a number, unit, sign, or comparison error"
    if label == "entity_time_confusion":
        return label, "year_filter_or_oracle_verify", 0.85, "answer appears to mix entity, period, or report-year information"
    if label == "under_answering":
        return label, "expand_context", 0.70, "answer is incomplete despite partial support"
    return label or "unknown", "manual_review", 0.50, "unmapped failure label"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    cases = read_jsonl(args.input)
    out_rows = []
    counts: dict[str, int] = defaultdict(int)
    for case in cases:
        detected_label, action, confidence, note = detect(case)
        counts[detected_label] += 1
        out_rows.append(
            {
                "failure_case_id": case["failure_case_id"],
                "case_id": case["case_id"],
                "question_id": case["question_id"],
                "scenario": case["scenario"],
                "question_type": case["question_type"],
                "model": case["model"],
                "baseline_setting": case["baseline_setting"],
                "baseline_failure_label": case["baseline_failure_label"],
                "detected_failure_label": detected_label,
                "detector_action": action,
                "detector_confidence": f"{confidence:.2f}",
                "detector_note": note,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()) if out_rows else [])
        if out_rows:
            writer.writeheader()
            writer.writerows(out_rows)

    summary = {
        "input": str(args.input),
        "output": str(args.output),
        "rows": len(out_rows),
        "detected_failure_label_counts": dict(sorted(counts.items())),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
