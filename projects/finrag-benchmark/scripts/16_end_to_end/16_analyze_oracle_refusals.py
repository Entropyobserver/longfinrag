#!/usr/bin/env python3
"""Analyze answerable oracle-evidence errors and refusals."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "results" / "16_end_to_end" / "qa"
METRICS = RESULT_ROOT / "evaluation" / "e2e_metrics_v3.csv"
INPUTS = RESULT_ROOT / "inputs" / "e2e_inputs.jsonl"
GENERATIONS = RESULT_ROOT / "generations" / "e2e_generations_final_v2.jsonl"
OUTPUT_JSON = RESULT_ROOT / "evaluation" / "oracle_refusal_analysis.json"
OUTPUT_CSV = RESULT_ROOT / "evaluation" / "oracle_refusal_cases.csv"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    inputs = {
        row["input_id"]: row
        for row in load_jsonl(INPUTS)
        if row.get("setting") == "oracle_evidence"
    }
    generations = {
        row["input_id"]: row
        for row in load_jsonl(GENERATIONS)
        if row.get("setting") == "oracle_evidence" and not row.get("error")
    }

    with METRICS.open("r", encoding="utf-8-sig", newline="") as handle:
        metric_rows = list(csv.DictReader(handle))

    cases = []
    all_errors = []
    for row in metric_rows:
        if row.get("setting") != "oracle_evidence" or row.get("is_answerable") != "True":
            continue
        if row.get("answer_correct") != "False":
            continue
        input_id = f"{row['question_id']}::oracle_evidence"
        input_row = inputs.get(input_id, {})
        generation = generations.get(input_id, {})

        gold_ids = [item for item in input_row.get("gold_evidence_object_ids", []) if item]
        prompt = input_row.get("prompt", "")
        prompt_ranks = {int(value) for value in re.findall(r"(?m)^\[(\d+)\] ", prompt)}
        evidence = input_row.get("provided_evidence", [])
        full_evidence_chars = sum(len(" ".join((item.get("text") or "").split())) for item in evidence)
        error = row.get("primary_error") or "unspecified"
        refused = row.get("abstained") == "True"
        case = {
            "question_id": row["question_id"],
            "question_type": input_row.get("question_type"),
            "report_year": input_row.get("report_year"),
            "primary_error": error,
            "refused": refused,
            "gold_evidence_count": len(gold_ids),
            "evidence_blocks_provided": len(evidence),
            "evidence_blocks_visible_in_prompt": len(prompt_ranks),
            "all_evidence_blocks_entered_prompt": len(prompt_ranks) == len(evidence),
            "full_evidence_text_chars": full_evidence_chars,
            "evidence_text_exceeds_6000_char_budget": full_evidence_chars > 6000,
            "prompt_chars": len(prompt),
            "generated_answer": generation.get("generated_answer", ""),
            "question": input_row.get("question", ""),
            "reason": row.get("reason", ""),
        }
        all_errors.append(case)
        if refused:
            cases.append(case)

    summary = {
        "oracle_answerable_errors": len(all_errors),
        "oracle_refusals": len(cases),
        "error_types": dict(sorted(Counter(row["primary_error"] for row in all_errors).items())),
        "refusals_by_question_type": dict(sorted(Counter(row["question_type"] for row in cases).items())),
        "refusals_by_gold_evidence_count": {
            str(key): value
            for key, value in sorted(Counter(row["gold_evidence_count"] for row in cases).items())
        },
        "refusals_with_all_evidence_blocks_entered": sum(row["all_evidence_blocks_entered_prompt"] for row in cases),
        "refusals_with_missing_evidence_blocks": sum(
            not row["all_evidence_blocks_entered_prompt"] for row in cases
        ),
        "refusals_where_evidence_text_exceeded_6000_chars": sum(
            row["evidence_text_exceeds_6000_char_budget"] for row in cases
        ),
        "interpretation": (
            "Evidence-block counts show whether every annotated object entered the prompt. The character-budget check "
            "shows where an entered block may have been clipped, but it does not by itself establish why the generator abstained."
        ),
    }

    OUTPUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
