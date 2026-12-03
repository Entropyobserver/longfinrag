#!/usr/bin/env python3
"""Keep one preferred row per end-to-end generation key.

The latest successful row wins. If a key has never succeeded, the latest
failed row is retained so that the failure remains inspectable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "results/16_end_to_end/qa/generations/e2e_generations_final_v2.jsonl"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    preferred: dict[tuple[str, str], dict] = {}
    for row in rows:
        key = (row["input_id"], row["model"])
        current = preferred.get(key)
        if current is None or not row.get("error") or current.get("error"):
            preferred[key] = row

    compacted = sorted(
        preferred.values(),
        key=lambda row: (row["question_id"], row["setting"], row["model"]),
    )
    temporary = args.input.with_suffix(args.input.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in compacted:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(args.input)
    print(
        json.dumps(
            {
                "input_rows": len(rows),
                "output_rows": len(compacted),
                "successful_rows": sum(not row.get("error") for row in compacted),
                "failed_rows": sum(bool(row.get("error")) for row in compacted),
                "output": str(args.input),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
