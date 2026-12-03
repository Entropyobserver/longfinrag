#!/usr/bin/env python3
"""Build five contiguous, report-year-grouped evaluation folds."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


DEFAULT_INPUT = Path("results/02_eval_corpus/eval_questions.jsonl")
DEFAULT_OUTPUT = Path("results/17_failure_aware_rag/heldout_eval/year_grouped_folds.json")


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rows = load_jsonl(args.input)
    years = sorted({int(row["report_year"]) for row in rows})
    if len(years) != 15:
        raise ValueError(f"Expected 15 report years, found {len(years)}: {years}")

    folds = []
    for fold_id, start in enumerate(range(0, len(years), 3), start=1):
        test_years = years[start:start + 3]
        fold_rows = [row for row in rows if int(row["report_year"]) in test_years]
        folds.append({
            "fold_id": fold_id,
            "test_years": test_years,
            "train_years": [year for year in years if year not in test_years],
            "questions": len(fold_rows),
            "answerable": sum(bool(row.get("is_answerable")) for row in fold_rows),
            "unanswerable": sum(not bool(row.get("is_answerable")) for row in fold_rows),
            "question_type_counts": dict(sorted(Counter(row["question_type"] for row in fold_rows).items())),
        })

    payload = {
        "method": "five contiguous three-year held-out folds",
        "gold_used_for_fold_assignment": False,
        "years": years,
        "folds": folds,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
