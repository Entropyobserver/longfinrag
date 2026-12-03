#!/usr/bin/env python3
"""Summarize human-scored end-to-end RAG evaluation results."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results" / "16_end_to_end"
HUMAN_EVAL = OUTPUT_DIR / "qa" / "review" / "e2e_human_eval_final_v2.csv"


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def as_bool(value: str) -> bool | None:
    value = (value or "").strip().lower()
    if value in {"1", "yes", "true", "y"}:
        return True
    if value in {"0", "no", "false", "n"}:
        return False
    return None


def is_answerable(row: dict) -> bool:
    return str(row.get("is_answerable", "")).strip().lower() == "true"


def rate(values: list[bool]) -> float | str:
    return round(sum(values) / len(values), 6) if values else ""


def summarize_group(rows: list[dict], model: str, setting: str) -> dict:
    answerable = [row for row in rows if is_answerable(row)]
    unanswerable = [row for row in rows if not is_answerable(row)]
    answer_correct = [as_bool(row.get("answer_correct")) for row in answerable]
    faithfulness = [as_bool(row.get("evidence_faithful")) for row in rows if row.get("generated_answer", "").strip()]
    citations = [as_bool(row.get("citation_correct")) for row in rows if row.get("setting") != "closed_book"]
    abstention = [as_bool(row.get("abstention_correct")) for row in unanswerable]

    missing = sum(
        value is None
        for row in rows
        for value in [
            as_bool(row.get("answer_correct")) if is_answerable(row) else True,
            as_bool(row.get("evidence_faithful")) if row.get("generated_answer", "").strip() else True,
            as_bool(row.get("citation_correct")) if row.get("setting") != "closed_book" else True,
            as_bool(row.get("abstention_correct")) if not is_answerable(row) else True,
        ]
    )

    return {
        "model": model,
        "setting": setting,
        "n": len(rows),
        "answerable_n": len(answerable),
        "unanswerable_n": len(unanswerable),
        "answer_accuracy": rate([value for value in answer_correct if value is not None]),
        "faithfulness": rate([value for value in faithfulness if value is not None]),
        "citation_accuracy": rate([value for value in citations if value is not None]),
        "abstention_accuracy": rate([value for value in abstention if value is not None]),
        "missing_judgments": missing,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HUMAN_EVAL)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "qa" / "evaluation" / "e2e_human_summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(args.input)

    rows = read_csv(args.input)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["setting"])].append(row)

    summary_rows = [
        summarize_group(group, model, setting)
        for (model, setting), group in sorted(groups.items())
    ]
    write_csv(args.output, summary_rows)
    print(json.dumps({"output": str(args.output.relative_to(PROJECT_ROOT)), "rows": len(summary_rows)}, indent=2))


if __name__ == "__main__":
    main()
