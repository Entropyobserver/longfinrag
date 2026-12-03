#!/usr/bin/env python3
"""Prepare a stratified and risk-focused review sample for calibrated E2E judgments."""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "results" / "16_end_to_end"
INPUTS = RESULTS / "qa" / "inputs" / "e2e_inputs.jsonl"
OBJECTIVE = RESULTS / "qa" / "evaluation" / "e2e_objective_metrics_final_v2.csv"
PREVIOUS = RESULTS / "qa" / "evaluation" / "e2e_judge_metrics_llama33_70b_v2.csv"
CURRENT = RESULTS / "qa" / "evaluation" / "e2e_metrics_v3.csv"
OUTPUT = RESULTS / "qa" / "review" / "e2e_review_100_v3.csv"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def evidence_text(item: dict, max_chars: int = 5000) -> str:
    blocks = []
    for evidence in item.get("provided_evidence", []):
        text = " ".join((evidence.get("text") or "").split())
        blocks.append(f"[{evidence.get('rank')}] {text}")
    return "\n".join(blocks)[:max_chars]


def main() -> None:
    input_index = {(row["question_id"], row["setting"]): row for row in load_jsonl(INPUTS)}
    objective = {row["input_id"]: row for row in load_csv(OBJECTIVE)}
    previous = {(row["question_id"], row["setting"]): row for row in load_csv(PREVIOUS)}
    current = load_csv(CURRENT)

    enriched = []
    for row in current:
        key = (row["question_id"], row["setting"])
        item = input_index[key]
        token_f1_text = objective[f"{row['question_id']}::{row['setting']}"]["token_f1"]
        token_f1 = float(token_f1_text) if token_f1_text else 0.0
        previous_correct = previous[key]["answer_correct"] == "True"
        current_correct = row["answer_correct"] == "True"
        disagreement = previous_correct != current_correct
        risk = 10.0 if disagreement else 0.0
        if row["is_answerable"] == "True" and row["abstained"] == "False":
            risk += (1.0 - token_f1) if current_correct else token_f1
        if row["question_type"] == "visual_chart_layout":
            risk += 1.0
        enriched.append(
            {
                **row,
                "question": item["question"],
                "gold_answer": item.get("gold_answer", ""),
                "provided_evidence": evidence_text(item),
                "token_f1": f"{token_f1:.6f}",
                "previous_answer_correct": previous_correct,
                "previous_current_disagree": disagreement,
                "risk": risk,
            }
        )

    selected = []
    selected_keys = set()
    by_setting = defaultdict(list)
    for row in enriched:
        by_setting[row["setting"]].append(row)

    # Ten high-risk cases per setting emphasize rubric disagreements and metric outliers.
    for setting, rows in sorted(by_setting.items()):
        for row in sorted(rows, key=lambda value: (-value["risk"], value["question_id"]))[:10]:
            row = dict(row)
            row["review_sample"] = "risk_focused"
            selected.append(row)
            selected_keys.add((row["question_id"], row["setting"]))

    # Fifteen additional cases per setting are sampled round-robin across question types.
    rng = random.Random(20260825)
    for setting, rows in sorted(by_setting.items()):
        pools = defaultdict(list)
        for row in rows:
            if (row["question_id"], row["setting"]) not in selected_keys:
                pools[row["question_type"]].append(row)
        for pool in pools.values():
            rng.shuffle(pool)
        types = sorted(pools)
        added = 0
        while added < 15:
            progressed = False
            for question_type in types:
                if added >= 15:
                    break
                if pools[question_type]:
                    row = dict(pools[question_type].pop())
                    row["review_sample"] = "stratified_random"
                    selected.append(row)
                    selected_keys.add((row["question_id"], row["setting"]))
                    added += 1
                    progressed = True
            if not progressed:
                raise RuntimeError(f"Insufficient review candidates for {setting}")

    selected.sort(key=lambda row: (row["review_sample"], row["setting"], row["question_type"], row["question_id"]))
    output_rows = []
    for index, row in enumerate(selected, start=1):
        output_rows.append(
            {
                "review_id": f"e2e_review_{index:03d}",
                "review_sample": row["review_sample"],
                "question_id": row["question_id"],
                "setting": row["setting"],
                "question_type": row["question_type"],
                "is_answerable": row["is_answerable"],
                "question": row["question"],
                "gold_answer": row["gold_answer"],
                "generated_answer": row["generated_answer"],
                "provided_evidence": row["provided_evidence"],
                "judge_answer_correct": row["answer_correct"],
                "judge_answer_complete": row["answer_complete"],
                "judge_evidence_faithful": row["evidence_faithful"],
                "judge_citation_correct": row["citation_correct"],
                "judge_abstention_appropriate": row["abstention_appropriate"],
                "judge_reference_ambiguity": row["reference_ambiguity"],
                "judge_primary_error": row["primary_error"],
                "judge_required_facts": row["required_facts"],
                "judge_reference_check": row["reference_check"],
                "judge_reason": row["reason"],
                "token_f1": row["token_f1"],
                "previous_answer_correct": row["previous_answer_correct"],
                "previous_current_disagree": row["previous_current_disagree"],
                "review_answer_correct": "",
                "review_answer_complete": "",
                "review_evidence_faithful": "",
                "review_citation_correct": "",
                "review_abstention_appropriate": "",
                "review_reference_ambiguity": "",
                "review_primary_error": "",
                "review_notes": "",
            }
        )
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    print(json.dumps({"output": str(OUTPUT), "rows": len(output_rows), "settings": dict(sorted((key, len(value)) for key, value in by_setting.items()))}, indent=2))


if __name__ == "__main__":
    main()
