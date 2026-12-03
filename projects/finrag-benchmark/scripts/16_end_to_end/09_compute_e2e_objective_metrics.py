#!/usr/bin/env python3
"""Compute objective diagnostics for completed end-to-end QA generations."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "results" / "16_end_to_end"
INPUTS = RESULTS / "qa" / "inputs" / "e2e_inputs.jsonl"
GENERATIONS = RESULTS / "qa" / "generations" / "e2e_generations_final_v2.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normalize(text: str) -> str:
    text = re.sub(r"\[\d+\]", " ", text.lower())
    return " ".join(re.findall(r"[a-z0-9]+(?:[.,%-][0-9]+)?", text))


def token_f1(gold: str, prediction: str) -> float:
    gold_tokens = normalize(gold).split()
    pred_tokens = normalize(prediction).split()
    if not gold_tokens or not pred_tokens:
        return float(gold_tokens == pred_tokens)
    overlap = sum((Counter(gold_tokens) & Counter(pred_tokens)).values())
    if not overlap:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


def mean(rows: list[dict], field: str) -> float | str:
    values = [float(row[field]) for row in rows if row[field] != ""]
    return round(sum(values) / len(values), 6) if values else ""


def summarize(rows: list[dict], group_name: str, group_value: str) -> dict:
    return {
        "group": group_name,
        "value": group_value,
        "n": len(rows),
        "answerable_n": sum(row["is_answerable"] for row in rows),
        "exact_match": mean(rows, "exact_match"),
        "token_f1": mean(rows, "token_f1"),
        "answerable_abstention_rate": mean(rows, "answerable_abstention"),
        "unanswerable_abstention_accuracy": mean(rows, "unanswerable_abstention_correct"),
        "citation_format_compliance": mean(rows, "citation_format_compliant"),
        "context_any_gold": mean(rows, "context_any_gold"),
        "context_complete_gold": mean(rows, "context_complete_gold"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--generations", type=Path, default=GENERATIONS)
    parser.add_argument("--rows-output", type=Path, default=RESULTS / "qa" / "evaluation" / "e2e_objective_metrics_final_v2.csv")
    parser.add_argument("--summary-output", type=Path, default=RESULTS / "qa" / "evaluation" / "e2e_objective_summary_final_v2.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inputs = {row["input_id"]: row for row in load_jsonl(args.inputs)}
    generations = {}
    for row in load_jsonl(args.generations):
        if not row.get("error"):
            generations[(row["input_id"], row["model"])] = row

    rows = []
    for (input_id, model), generation in sorted(generations.items()):
        item = inputs[input_id]
        answer = generation.get("generated_answer", "").strip()
        abstained = normalize(answer) == "insufficient evidence"
        answerable = bool(item.get("is_answerable"))
        gold_ids = {value for value in item.get("gold_evidence_object_ids", []) if value}
        provided_ids = {
            evidence.get("object_id")
            for evidence in item.get("provided_evidence", [])
            if evidence.get("object_id")
        }
        citations = [int(value) for value in re.findall(r"\[(\d+)\]", answer)]
        evidence_count = len(item.get("provided_evidence", []))
        citation_applicable = item["setting"] != "closed_book" and not abstained
        rows.append(
            {
                "input_id": input_id,
                "question_id": item["question_id"],
                "model": model,
                "setting": item["setting"],
                "question_type": item["question_type"],
                "is_answerable": answerable,
                "exact_match": int(answerable and normalize(answer) == normalize(item.get("gold_answer", ""))),
                "token_f1": round(token_f1(item.get("gold_answer", ""), answer), 6) if answerable else "",
                "abstained": int(abstained),
                "answerable_abstention": int(abstained) if answerable else "",
                "unanswerable_abstention_correct": int(abstained) if not answerable else "",
                "citation_count": len(citations),
                "citation_format_compliant": (
                    int(bool(citations) and all(1 <= value <= evidence_count for value in citations))
                    if citation_applicable
                    else ""
                ),
                "context_any_gold": int(bool(gold_ids & provided_ids)) if answerable else "",
                "context_complete_gold": int(bool(gold_ids) and gold_ids <= provided_ids) if answerable else "",
            }
        )

    summary = []
    for setting, group in sorted(defaultdict(list, {key: [row for row in rows if row["setting"] == key] for key in {row["setting"] for row in rows}}).items()):
        summary.append(summarize(group, "setting", setting))
    for question_type in sorted({row["question_type"] for row in rows}):
        group = [row for row in rows if row["question_type"] == question_type]
        summary.append(summarize(group, "question_type", question_type))

    write_csv(args.rows_output, rows)
    write_csv(args.summary_output, summary)
    print(
        json.dumps(
            {
                "generation_keys": len(generations),
                "metric_rows": len(rows),
                "summary_rows": len(summary),
                "rows_output": str(args.rows_output),
                "summary_output": str(args.summary_output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
