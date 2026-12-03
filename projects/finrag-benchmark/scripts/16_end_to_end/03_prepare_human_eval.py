#!/usr/bin/env python3
"""Prepare a CSV for human evaluation of generated end-to-end answers."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results" / "16_end_to_end"
INPUTS = OUTPUT_DIR / "qa" / "inputs" / "e2e_inputs.jsonl"
GENERATIONS = OUTPUT_DIR / "qa" / "generations" / "e2e_generations_final_v2.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def evidence_summary(evidence: list[dict], max_chars: int = 900) -> str:
    blocks = []
    for ev in evidence:
        text = " ".join((ev.get("text") or "").split())
        blocks.append(f"[{ev.get('rank')}] {ev.get('document_id')} p.{ev.get('page')}: {text}")
    joined = "\n".join(blocks)
    return joined if len(joined) <= max_chars else joined[: max_chars - 3] + "..."


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--generations", type=Path, default=GENERATIONS)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "qa" / "review" / "e2e_human_eval_final_v2.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.inputs.exists():
        raise FileNotFoundError(args.inputs)
    if not args.generations.exists():
        raise FileNotFoundError(args.generations)

    inputs = {row["input_id"]: row for row in load_jsonl(args.inputs)}
    rows = []
    generations = [gen for gen in load_jsonl(args.generations) if not gen.get("error")]
    for gen in generations:
        inp = inputs.get(gen["input_id"], {})
        rows.append(
            {
                "input_id": gen["input_id"],
                "question_id": gen["question_id"],
                "question_type": gen["question_type"],
                "setting": gen["setting"],
                "model": gen["model"],
                "is_answerable": gen["is_answerable"],
                "question": inp.get("question", ""),
                "gold_answer": inp.get("gold_answer", ""),
                "generated_answer": gen.get("generated_answer", ""),
                "provided_evidence_summary": evidence_summary(inp.get("provided_evidence", [])),
                "citation_correct": "",
                "answer_correct": "",
                "evidence_faithful": "",
                "abstention_correct": "",
                "notes": gen.get("error", ""),
            }
        )

    write_csv(args.output, rows)
    output_path = args.output.resolve()
    try:
        output_name = str(output_path.relative_to(PROJECT_ROOT))
    except ValueError:
        output_name = str(output_path)
    print(json.dumps({"output": output_name, "rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
