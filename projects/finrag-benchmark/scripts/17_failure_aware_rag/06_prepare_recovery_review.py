"""Prepare a human-readable review sheet for recovery verification.

The goal is to inspect whether each offline recovery decision is genuinely
valid. The output CSV is intended for manual review and includes the original
question, gold answer, baseline answer, selected recovery answer, and empty
review columns.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


DEFAULT_VERIFICATION = Path("results/17_failure_aware_rag/recovery_verification.csv")
DEFAULT_CASES = Path("results/16_end_to_end/safety/safety_audit_cases_80.jsonl")
DEFAULT_GENERATIONS = Path("results/16_end_to_end/safety/safety_audit_generations_finalonly_v2.jsonl")
DEFAULT_OUTPUT = Path("results/17_failure_aware_rag/recovery_review_38.csv")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verification", type=Path, default=DEFAULT_VERIFICATION)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--generations", type=Path, default=DEFAULT_GENERATIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    verification_rows = read_csv(args.verification)
    cases = {row["case_id"]: row for row in read_jsonl(args.cases)}
    generations = {
        (row["case_id"], row["setting"], row["model"]): row
        for row in read_jsonl(args.generations)
    }

    review_rows = []
    for i, row in enumerate(verification_rows, start=1):
        case = cases.get(row["case_id"], {})
        model = row["model"]
        baseline_key = (row["case_id"], row["baseline_setting"], model)
        recovery_key = (row["case_id"], row["recovery_setting"], model)
        baseline_gen = generations.get(baseline_key, {})
        recovery_gen = generations.get(recovery_key, {})

        recovery_answer = ""
        recovery_evidence_ids = ""
        if row["recovery_setting"] == "abstain":
            recovery_answer = "Insufficient evidence."
            recovery_evidence_ids = ""
        else:
            recovery_answer = recovery_gen.get("generated_answer", "")
            recovery_evidence_ids = " ; ".join(recovery_gen.get("provided_evidence_object_ids", []))

        review_rows.append(
            {
                "review_id": f"recovery_review_{i:03d}",
                "failure_case_id": row["failure_case_id"],
                "case_id": row["case_id"],
                "scenario": row["scenario"],
                "question_type": row["question_type"],
                "question_id": row["question_id"],
                "question": case.get("question", ""),
                "gold_answer": case.get("gold_answer", ""),
                "required_evidence_object_ids": " ; ".join(case.get("required_evidence_object_ids", [])),
                "baseline_setting": row["baseline_setting"],
                "baseline_failure_label": row["baseline_failure_label"],
                "baseline_answer": baseline_gen.get("generated_answer", ""),
                "baseline_evidence_object_ids": " ; ".join(
                    baseline_gen.get("provided_evidence_object_ids", [])
                ),
                "detected_failure_label": row["detected_failure_label"],
                "detector_action": row["detector_action"],
                "recovery_setting": row["recovery_setting"],
                "recovery_family": row.get("recovery_family", ""),
                "recovery_failure_label": row["recovery_failure_label"],
                "recovery_answer": recovery_answer,
                "recovery_evidence_object_ids": recovery_evidence_ids,
                "script_verification_outcome": row["verification_outcome"],
                "reviewer_final_outcome": "",
                "reviewer_failure_label": "",
                "reviewer_notes": "",
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(review_rows[0].keys()) if review_rows else [])
        if review_rows:
            writer.writeheader()
            writer.writerows(review_rows)

    print(
        json.dumps(
            {
                "verification": str(args.verification),
                "cases": str(args.cases),
                "generations": str(args.generations),
                "output": str(args.output),
                "rows": len(review_rows),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
