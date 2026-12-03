#!/usr/bin/env python3
"""Create reproducible cross-method examples for the RQ2 error analysis."""

from __future__ import annotations

import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results" / "09_error_analysis"
INPUT_PATH = OUTPUT_DIR / "cross_model_failure_by_question.jsonl"

METHODS = ["BM25-year", "BGE-M3-year", "Hybrid BM25+BGE"]
CASES = [
    {
        "case": "Dense retrieval succeeds",
        "question_id": "equinor_2011_q005",
        "interpretation": "Dense retrieval resolves an object-level BM25 miss.",
    },
    {
        "case": "Hybrid retrieval recovers a dense miss",
        "question_id": "equinor_2010_q045",
        "interpretation": "Fusion keeps the lexical match that dense retrieval misses.",
    },
    {
        "case": "All methods miss the exact object",
        "question_id": "equinor_2010_q044",
        "interpretation": "Reaching the correct page does not guarantee exact-object retrieval.",
    },
]


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    indexed = {
        (row["question_id"], row["method"]): row
        for row in load_jsonl(INPUT_PATH)
    }

    output_rows: list[dict] = []
    for case in CASES:
        selected = [indexed[(case["question_id"], method)] for method in METHODS]
        output_rows.append(
            {
                "case": case["case"],
                "question_id": case["question_id"],
                "question": selected[0]["question"],
                "bm25_year": selected[0]["failure_type"],
                "bge_m3_year": selected[1]["failure_type"],
                "hybrid_bm25_bge": selected[2]["failure_type"],
                "interpretation": case["interpretation"],
            }
        )

    write_csv(OUTPUT_DIR / "cross_method_qualitative_cases.csv", output_rows)
    with (OUTPUT_DIR / "cross_method_qualitative_cases.json").open("w", encoding="utf-8") as handle:
        json.dump(output_rows, handle, ensure_ascii=False, indent=2)

    print(json.dumps({"cases": len(output_rows)}, indent=2))


if __name__ == "__main__":
    main()
