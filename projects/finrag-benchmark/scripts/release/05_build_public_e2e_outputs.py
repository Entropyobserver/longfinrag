#!/usr/bin/env python3
"""Build public end-to-end outputs without redistributing report text."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
GENERATIONS = ROOT / "results" / "16_end_to_end" / "qa" / "generations" / "e2e_generations_final_v2.jsonl"
JUDGMENTS = ROOT / "results" / "16_end_to_end" / "qa" / "evaluation" / "e2e_judgments_v3.jsonl"
OUTPUT = ROOT / "release" / "github-snapshot" / "results" / "end_to_end"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def latest_success(rows: list[dict], key: str) -> list[dict]:
    selected = {}
    for row in rows:
        if not row.get("error"):
            selected[row[key]] = row
    return [selected[item] for item in sorted(selected)]


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)

    generations = latest_success(load_jsonl(GENERATIONS), "input_id")
    public_generations = []
    for row in generations:
        evidence_ids = [
            {
                "object_id": item.get("object_id"),
                "document_id": item.get("document_id"),
                "report_year": item.get("report_year"),
                "page": item.get("page"),
                "rank": item.get("rank"),
            }
            for item in row.get("provided_evidence", [])
        ]
        public_generations.append({
            "input_id": row["input_id"],
            "question_id": row["question_id"],
            "question_type": row.get("question_type"),
            "is_answerable": row.get("is_answerable"),
            "setting": row["setting"],
            "provider": row.get("provider"),
            "model": row.get("model"),
            "prompt_version": row.get("prompt_version"),
            "evidence_identifiers": evidence_ids,
            "generated_answer": row.get("generated_answer"),
        })

    judgments = latest_success(load_jsonl(JUDGMENTS), "question_id")
    public_judgments = [{
        "question_id": row["question_id"],
        "judge_provider": row.get("judge_provider"),
        "judge_model": row.get("judge_model"),
        "judge_version": row.get("judge_version"),
        "candidate_to_setting": row.get("candidate_to_setting"),
        "judgments": row.get("judgments"),
    } for row in judgments]

    if len(public_generations) != 2880:
        raise ValueError(f"Expected 2,880 successful generations, found {len(public_generations)}")
    if len(public_judgments) != 720:
        raise ValueError(f"Expected 720 successful judgments, found {len(public_judgments)}")

    write_jsonl(OUTPUT / "generations.jsonl", public_generations)
    write_jsonl(OUTPUT / "judgments.jsonl", public_judgments)
    (OUTPUT / "README.md").write_text(
        "# End-to-end evaluation outputs\n\n"
        "`generations.jsonl` contains the 2,880 successful generated answers used in the paper. "
        "Evidence is represented by report, page, and object identifiers; publisher-owned report text "
        "and raw prompts containing that text are excluded.\n\n"
        "`judgments.jsonl` contains the 720 successful structured evaluator outputs. Raw failed API "
        "requests and provider usage metadata are excluded. Prompt construction and evaluation logic "
        "are provided in `scripts/16_end_to_end/`.\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "generations": len(public_generations),
        "judgments": len(public_judgments),
        "output": str(OUTPUT.relative_to(ROOT)),
        "publisher_text_included": False,
    }, indent=2))


if __name__ == "__main__":
    main()
