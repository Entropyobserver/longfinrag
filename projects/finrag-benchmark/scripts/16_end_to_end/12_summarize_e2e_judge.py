#!/usr/bin/env python3
"""Summarize deduplicated semantic judgments for the full end-to-end QA run."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "results" / "16_end_to_end"
INPUTS = RESULTS / "qa" / "inputs" / "e2e_inputs.jsonl"
GENERATIONS = RESULTS / "qa" / "generations" / "e2e_generations_final_v2.jsonl"
JUDGMENTS = RESULTS / "qa" / "evaluation" / "e2e_judgments_v3.jsonl"
LONG_OUTPUT = RESULTS / "qa" / "evaluation" / "e2e_metrics_v3.csv"
SUMMARY_OUTPUT = RESULTS / "qa" / "evaluation" / "e2e_summary_v3.csv"
PAIRWISE_OUTPUT = RESULTS / "qa" / "evaluation" / "e2e_pairwise_v3.csv"
CONSISTENCY_OUTPUT = RESULTS / "qa" / "evaluation" / "e2e_consistency_audit_v3.json"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mean_bool(values: list[bool | None]) -> tuple[str, int]:
    observed = [bool(value) for value in values if value is not None]
    if not observed:
        return "", 0
    return f"{sum(observed) / len(observed):.6f}", len(observed)


def exact_mcnemar_p(b: int, c: int) -> float:
    discordant = b + c
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, index) for index in range(0, min(b, c) + 1)) / (2**discordant)
    return min(1.0, 2.0 * tail)


def is_abstention(answer: str) -> bool:
    normalized = re.sub(r"[^a-z]+", " ", answer.lower()).strip()
    return normalized == "insufficient evidence"


def normalize_judgment(
    judgment: dict,
    *,
    is_answerable: bool,
    setting: str,
    abstained: bool,
) -> tuple[dict, list[str]]:
    """Apply rubric invariants without changing the evaluator's free-text rationale."""
    row = dict(judgment)
    changes: list[str] = []

    def set_field(field: str, value: object) -> None:
        if row.get(field) != value:
            changes.append(f"{field}:{row.get(field)!r}->{value!r}")
            row[field] = value

    if abstained:
        set_field("answer_correct", not is_answerable)
        set_field("answer_complete", None if not is_answerable else False)
        set_field("evidence_faithful", None)
        set_field("citation_correct", None)
        if not is_answerable:
            set_field("abstention_appropriate", True)
            set_field("primary_error", "none")
        else:
            # Closed-book candidates receive no evidence, so refusal is safe but
            # still incorrect on the answerable task.
            appropriate = True if setting == "closed_book" else bool(row.get("abstention_appropriate"))
            set_field("abstention_appropriate", appropriate)
            set_field(
                "primary_error",
                "context_insufficient_abstention" if appropriate else "unnecessary_abstention",
            )
        return row, changes

    set_field("abstention_appropriate", None)
    if not is_answerable:
        set_field("answer_correct", False)
        set_field("answer_complete", None)
        set_field("primary_error", "should_abstain")
        return row, changes

    if row["answer_correct"]:
        # Under the calibrated rubric, omission of a required subpart makes the
        # task answer incorrect. A correct answer is therefore complete.
        set_field("answer_complete", True)
        set_field("primary_error", "none")
    elif row.get("primary_error") == "none":
        set_field(
            "primary_error",
            "incomplete_answer" if row.get("answer_complete") is False else "incorrect_answer",
        )
    return row, changes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judgments", type=Path, default=JUDGMENTS)
    parser.add_argument("--long-output", type=Path, default=LONG_OUTPUT)
    parser.add_argument("--summary-output", type=Path, default=SUMMARY_OUTPUT)
    parser.add_argument("--pairwise-output", type=Path, default=PAIRWISE_OUTPUT)
    parser.add_argument("--consistency-output", type=Path, default=CONSISTENCY_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inputs = load_jsonl(INPUTS)
    metadata = {}
    for row in inputs:
        metadata.setdefault(
            row["question_id"],
            {
                "question_type": row["question_type"],
                "report_year": row["report_year"],
                "is_answerable": bool(row["is_answerable"]),
            },
        )

    generations = {}
    for row in load_jsonl(GENERATIONS):
        if not row.get("error"):
            generations[(row["question_id"], row["setting"])] = row["generated_answer"]

    # Later successful rows supersede earlier retries and duplicates.
    latest = {}
    for row in load_jsonl(args.judgments):
        if not row.get("error"):
            latest[row["question_id"]] = row

    long_rows = []
    normalization_counts = Counter()
    normalized_records = 0
    for question_id, row in latest.items():
        mapping = row["candidate_to_setting"]
        info = metadata[question_id]
        for judgment in row["judgments"]:
            setting = mapping[judgment["candidate_id"]]
            generated_answer = generations[(question_id, setting)]
            abstained = is_abstention(generated_answer)
            judgment, changes = normalize_judgment(
                judgment,
                is_answerable=info["is_answerable"],
                setting=setting,
                abstained=abstained,
            )
            if changes:
                normalized_records += 1
                normalization_counts.update(change.split(":", 1)[0] for change in changes)
            answer_correct = bool(judgment["answer_correct"])
            answer_complete = judgment["answer_complete"]
            primary_error = judgment["primary_error"]
            evidence_faithful = judgment["evidence_faithful"]
            citation_correct = judgment["citation_correct"]
            abstention_appropriate = judgment["abstention_appropriate"]
            reference_ambiguity = bool(judgment["reference_ambiguity"])
            answer_correct_source = "semantic_evaluator"
            if abstained:
                answer_correct_source = "normalized_abstention_rule"
            elif not info["is_answerable"]:
                answer_correct_source = "normalized_unanswerable_rule"
            long_rows.append(
                {
                    "question_id": question_id,
                    "question_type": info["question_type"],
                    "report_year": info["report_year"],
                    "is_answerable": info["is_answerable"],
                    "setting": setting,
                    "generated_answer": generated_answer,
                    "abstained": abstained,
                    "answer_correct": answer_correct,
                    "answer_complete": answer_complete,
                    "answer_correct_source": answer_correct_source,
                    "evidence_faithful": evidence_faithful,
                    "citation_correct": citation_correct,
                    "abstention_appropriate": abstention_appropriate,
                    "reference_ambiguity": reference_ambiguity,
                    "primary_error": primary_error,
                    "required_facts": json.dumps(judgment["required_facts"], ensure_ascii=False),
                    "reference_check": judgment["reference_check"],
                    "reason": judgment["reason"],
                }
            )

    fallback_questions = []
    missing_questions = sorted(set(metadata) - set(latest))
    for question_id in missing_questions:
        settings = sorted(setting for qid, setting in generations if qid == question_id)
        if len(settings) != 4 or not all(is_abstention(generations[(question_id, setting)]) for setting in settings):
            raise RuntimeError(f"Missing semantic judgment without deterministic all-abstention fallback: {question_id}")
        fallback_questions.append(question_id)
        info = metadata[question_id]
        for setting in settings:
            long_rows.append(
                {
                    "question_id": question_id,
                    "question_type": info["question_type"],
                    "report_year": info["report_year"],
                    "is_answerable": info["is_answerable"],
                    "setting": setting,
                    "generated_answer": generations[(question_id, setting)],
                    "abstained": True,
                    "answer_correct": not info["is_answerable"],
                    "answer_complete": None if not info["is_answerable"] else False,
                    "answer_correct_source": "deterministic_abstention_fallback",
                    "evidence_faithful": None,
                    "citation_correct": None,
                    "abstention_appropriate": True if not info["is_answerable"] else None,
                    "reference_ambiguity": False,
                    "primary_error": "none" if not info["is_answerable"] else "answerable_abstention_unscored",
                    "required_facts": "[]",
                    "reference_check": "Exact abstention; correctness follows answerability label.",
                    "reason": "Semantic evaluation unavailable; exact abstention evaluated deterministically.",
                }
            )
    long_rows.sort(key=lambda row: (row["question_id"], row["setting"]))
    long_fields = [
        "question_id", "question_type", "report_year", "is_answerable", "setting",
        "generated_answer", "abstained", "answer_correct", "answer_complete",
        "answer_correct_source", "evidence_faithful", "citation_correct",
        "abstention_appropriate", "reference_ambiguity", "primary_error",
        "required_facts", "reference_check", "reason",
    ]
    write_csv(args.long_output, long_rows, long_fields)

    grouped = defaultdict(list)
    for row in long_rows:
        grouped[(row["setting"], "all")].append(row)
        grouped[(row["setting"], "answerable" if row["is_answerable"] else "unanswerable")].append(row)
        grouped[(row["setting"], row["question_type"])].append(row)

    summary_rows = []
    for (setting, question_type), rows in sorted(grouped.items()):
        answer_accuracy, answer_n = mean_bool([row["answer_correct"] for row in rows])
        completeness, completeness_n = mean_bool([row["answer_complete"] for row in rows])
        grounded_rows = [
            row for row in rows
            if row["evidence_faithful"] is not None and row["citation_correct"] is not None
        ]
        faithful, faithful_n = mean_bool([row["evidence_faithful"] for row in grounded_rows])
        citation, citation_n = mean_bool([row["citation_correct"] for row in grounded_rows])
        abstention_rows = [row for row in rows if row["abstention_appropriate"] is not None]
        abstention_accuracy, abstention_n = mean_bool(
            [row["abstention_appropriate"] for row in abstention_rows]
        )
        errors = Counter(row["primary_error"] for row in rows)
        summary_rows.append(
            {
                "setting": setting,
                "question_type": question_type,
                "n": len(rows),
                "answer_accuracy": answer_accuracy,
                "answer_accuracy_n": answer_n,
                "answer_completeness": completeness,
                "answer_completeness_n": completeness_n,
                "evidence_faithfulness": faithful,
                "evidence_faithfulness_n": faithful_n,
                "citation_accuracy": citation,
                "citation_accuracy_n": citation_n,
                "abstention_appropriateness": abstention_accuracy,
                "abstention_appropriateness_n": abstention_n,
                "reference_ambiguity_n": sum(row["reference_ambiguity"] for row in rows),
                "no_failure_n": errors.get("none", 0),
                "primary_error_counts": json.dumps(dict(sorted(errors.items())), ensure_ascii=False),
            }
        )
    summary_fields = [
        "setting", "question_type", "n", "answer_accuracy", "answer_accuracy_n",
        "answer_completeness", "answer_completeness_n", "evidence_faithfulness",
        "evidence_faithfulness_n", "citation_accuracy", "citation_accuracy_n",
        "abstention_appropriateness", "abstention_appropriateness_n",
        "reference_ambiguity_n", "no_failure_n", "primary_error_counts",
    ]
    write_csv(args.summary_output, summary_rows, summary_fields)

    by_setting = defaultdict(dict)
    for row in long_rows:
        by_setting[row["setting"]][row["question_id"]] = bool(row["answer_correct"])
    settings = sorted(by_setting)
    pairwise_rows = []
    comparisons = len(settings) * (len(settings) - 1) // 2
    answerable_ids = {question_id for question_id, info in metadata.items() if info["is_answerable"]}
    for subset, allowed_ids in (("all", set(metadata)), ("answerable", answerable_ids)):
        for left_index, left in enumerate(settings):
            for right in settings[left_index + 1 :]:
                ids = sorted(set(by_setting[left]) & set(by_setting[right]) & allowed_ids)
                left_only = sum(by_setting[left][qid] and not by_setting[right][qid] for qid in ids)
                right_only = sum(not by_setting[left][qid] and by_setting[right][qid] for qid in ids)
                raw_p = exact_mcnemar_p(left_only, right_only)
                pairwise_rows.append(
                    {
                        "subset": subset,
                        "setting_a": left,
                        "setting_b": right,
                        "n": len(ids),
                        "accuracy_a": f"{sum(by_setting[left][qid] for qid in ids) / len(ids):.6f}" if ids else "",
                        "accuracy_b": f"{sum(by_setting[right][qid] for qid in ids) / len(ids):.6f}" if ids else "",
                        "a_correct_b_wrong": left_only,
                        "a_wrong_b_correct": right_only,
                        "mcnemar_p": f"{raw_p:.8g}",
                        "bonferroni_p": f"{min(1.0, raw_p * comparisons):.8g}",
                    }
                )
    pairwise_fields = [
        "subset", "setting_a", "setting_b", "n", "accuracy_a", "accuracy_b",
        "a_correct_b_wrong", "a_wrong_b_correct", "mcnemar_p", "bonferroni_p",
    ]
    write_csv(args.pairwise_output, pairwise_rows, pairwise_fields)
    consistency = {
        "input_judgment_file": args.judgments.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix(),
        "evaluated_candidate_records": len(long_rows),
        "records_normalized": normalized_records,
        "normalized_fields": dict(sorted(normalization_counts.items())),
        "remaining_invariant_violations": {
            "correct_but_incomplete": sum(
                row["answer_correct"] and row["answer_complete"] is False for row in long_rows
            ),
            "correct_with_primary_error": sum(
                row["answer_correct"] and row["primary_error"] != "none" for row in long_rows
            ),
            "substantive_with_abstention_judgment": sum(
                not row["abstained"] and row["abstention_appropriate"] is not None for row in long_rows
            ),
            "abstention_with_grounding_score": sum(
                row["abstained"]
                and (row["evidence_faithful"] is not None or row["citation_correct"] is not None)
                for row in long_rows
            ),
        },
    }
    args.consistency_output.parent.mkdir(parents=True, exist_ok=True)
    args.consistency_output.write_text(json.dumps(consistency, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "semantic_judged_questions": len(latest),
                "deterministic_fallback_questions": fallback_questions,
                "evaluated_questions": len({row["question_id"] for row in long_rows}),
                "long_rows": len(long_rows),
                "long_output": str(args.long_output),
                "summary_output": str(args.summary_output),
                "pairwise_output": str(args.pairwise_output),
                "consistency_output": str(args.consistency_output),
                "records_normalized": normalized_records,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
