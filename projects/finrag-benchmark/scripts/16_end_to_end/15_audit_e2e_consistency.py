#!/usr/bin/env python3
"""Audit whether saved end-to-end generations match the current inputs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
QA_DIR = PROJECT_ROOT / "results" / "16_end_to_end" / "qa"
DEFAULT_INPUTS = QA_DIR / "inputs" / "e2e_inputs.jsonl"
DEFAULT_GENERATIONS = QA_DIR / "generations" / "e2e_generations_final_v2.jsonl"
DEFAULT_JUDGMENTS = QA_DIR / "evaluation" / "e2e_judgments_v3.jsonl"
DEFAULT_OUTPUT = QA_DIR / "evaluation" / "e2e_input_generation_consistency.json"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--generations", type=Path, default=DEFAULT_GENERATIONS)
    parser.add_argument("--judgments", type=Path, default=DEFAULT_JUDGMENTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inputs = {row["input_id"]: row for row in load_jsonl(args.inputs)}

    latest_generations: dict[tuple[str, str], dict] = {}
    for row in load_jsonl(args.generations):
        if not row.get("error"):
            latest_generations[(row["input_id"], row["model"])] = row

    models_by_input: dict[str, set[str]] = defaultdict(set)
    for input_id, model in latest_generations:
        models_by_input[input_id].add(model)

    missing_inputs = sorted(set(inputs) - set(models_by_input))
    stale_rows = []
    for (input_id, model), generation in sorted(latest_generations.items()):
        current = inputs.get(input_id)
        if current is None:
            continue
        changed_fields = []
        for field in ("prompt", "gold_answer", "gold_evidence_object_ids", "provided_evidence"):
            if generation.get(field) != current.get(field):
                changed_fields.append(field)
        if changed_fields:
            stale_rows.append(
                {
                    "input_id": input_id,
                    "question_id": current["question_id"],
                    "setting": current["setting"],
                    "model": model,
                    "changed_fields": changed_fields,
                }
            )

    stale_question_ids = sorted({row["question_id"] for row in stale_rows})
    judgment_counts = defaultdict(int)
    if args.judgments.exists():
        for row in load_jsonl(args.judgments):
            if not row.get("error"):
                judgment_counts[row["question_id"]] += 1

    report = {
        "status": "stale" if stale_rows or missing_inputs else "consistent",
        "current_input_rows": len(inputs),
        "successful_generation_rows": len(latest_generations),
        "missing_generation_input_ids": missing_inputs,
        "stale_generation_rows": len(stale_rows),
        "stale_question_count": len(stale_question_ids),
        "stale_question_ids": stale_question_ids,
        "stale_judgment_question_count": sum(question_id in judgment_counts for question_id in stale_question_ids),
        "details": stale_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
