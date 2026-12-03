#!/usr/bin/env python3
"""Apply audited benchmark repairs found during embedding and release checks."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BENCHMARK = (
    ROOT
    / "results/01_data_preparation/01_benchmark_generation/10_qa_audit_replacement"
    / "benchmark_candidate_720.jsonl"
)
CORPUS = ROOT / "results/02_eval_corpus/eval_corpus.jsonl"
AUDIT = BENCHMARK.parent / "embedding_contrast_audit_repairs.json"

MALFORMED_ID = "equinor_2019_strict_temp_003"
OLD_QUESTION = "How did there change from 2018 to 2019?"
NEW_QUESTION = "How did Equinor's exploration activity change from 2018 to 2019?"

EVIDENCE_ID = "equinor_2022_q009"
OLD_GOLD_ID = "equinor_2022_annual_report_p136_table_candidate01"
NEW_GOLD_ID = "equinor_2022_annual_report_p136_table_candidate05"

QUESTION_REPAIRS = {
    "equinor_2010_q048": (
        "What exact exact carbon capture utilization revenue does the 2010 report disclose?",
        "What exact carbon capture utilization revenue does the 2010 report disclose?",
    ),
    "equinor_2011_q029": (
        "corrected_question: In what year was Statoil formed by a decision of the Norwegian Storting?",
        "In what year was Statoil formed by a decision of the Norwegian Storting?",
    ),
    "equinor_2012_q044": (
        "What exact exact carbon capture utilization revenue does the 2012 report disclose?",
        "What exact carbon capture utilization revenue does the 2012 report disclose?",
    ),
    "equinor_2013_q042": (
        "What exact exact carbon capture utilization revenue does the 2013 report disclose?",
        "What exact carbon capture utilization revenue does the 2013 report disclose?",
    ),
    "equinor_2016_strict_text_001": (
        "what factual information is given about production?",
        "Which production platforms are included in the Oseberg area?",
    ),
    "equinor_2016_strict_text_002": (
        "what factual information is given about exploration wells?",
        "How many exploratory wells did Statoil and its partners complete in Norway in 2016, and how many discoveries did they make?",
    ),
    "equinor_2016_strict_text_003": (
        "what factual information is given about Ormen Lange?",
        "What is Ormen Lange, and who operates it?",
    ),
    "equinor_2019_q027": (
        "hat current financial investments did Equinor ASA report at 31 December 2019 and 2018?",
        "What current financial investments did Equinor ASA report at 31 December 2019 and 2018?",
    ),
    "equinor_2019_q048": (
        "What exact exact tax settlement amount by invoice number does the 2019 report disclose?",
        "What exact tax settlement amount by invoice number does the 2019 report disclose?",
    ),
    "equinor_2020_strict_text_001": (
        "what factual information is given about production and reserves?",
        "What development strengthened Equinor's ability to realise the potential of the NCS and grow internationally?",
    ),
    "equinor_2023_strict_text_001": (
        "what factual information is given about revenues and income?",
        "What are Equinor's corporate governance framework and processes designed to promote?",
    ),
    "equinor_2023_strict_text_002": (
        "what factual information is given about shares and dividends?",
        "Where are Equinor's shares listed, and which corporate governance code does the company follow?",
    ),
    "equinor_2024_q050": (
        "What exact exact carbon capture utilization revenue does the 2024 report disclose?",
        "What exact carbon capture utilization revenue does the 2024 report disclose?",
    ),
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def object_id(item: dict) -> str | None:
    return item.get("object_id") or item.get("unit_id")


def evidence_from_corpus(unit: dict) -> dict:
    return {
        "unit_id": unit["unit_id"],
        "object_id": unit["object_id"],
        "page": unit["page"],
        "object_type": unit["object_type"],
        "page_type": unit["page_type"],
        "text": unit["text"],
    }


def negative_from_corpus(unit: dict, reason: str) -> dict:
    return {
        "object_id": unit["object_id"],
        "unit_id": unit["unit_id"],
        "page": unit["page"],
        "reason": reason,
        "text": unit["text"],
    }


def main() -> None:
    rows = read_jsonl(BENCHMARK)
    corpus = {object_id(row): row for row in read_jsonl(CORPUS)}
    by_id = {row["question_id"]: row for row in rows}

    missing = {MALFORMED_ID, EVIDENCE_ID} - set(by_id)
    if missing:
        raise ValueError(f"Missing benchmark items: {sorted(missing)}")

    malformed = by_id[MALFORMED_ID]
    if malformed["question"] not in {OLD_QUESTION, NEW_QUESTION}:
        raise ValueError(f"Unexpected question text for {MALFORMED_ID}")
    malformed["question"] = NEW_QUESTION

    text_repairs = []
    for question_id, (old_question, new_question) in QUESTION_REPAIRS.items():
        if question_id not in by_id:
            raise ValueError(f"Missing benchmark item: {question_id}")
        item = by_id[question_id]
        if item["question"] not in {old_question, new_question}:
            raise ValueError(
                f"Unexpected question text for {question_id}: {item['question']!r}"
            )
        changed = item["question"] != new_question
        item["question"] = new_question
        text_repairs.append({
            "question_id": question_id,
            "action": "question_text_repair",
            "old_question": old_question,
            "new_question": new_question,
            "answer_and_evidence_unchanged": True,
            "changed_in_this_run": changed,
        })

    evidence_item = by_id[EVIDENCE_ID]
    current_gold = [object_id(item) for item in evidence_item.get("evidence", [])]
    if current_gold not in ([OLD_GOLD_ID], [NEW_GOLD_ID]):
        raise ValueError(f"Unexpected gold evidence for {EVIDENCE_ID}: {current_gold}")
    evidence_item["evidence"] = [evidence_from_corpus(corpus[NEW_GOLD_ID])]

    repaired_negatives = []
    for negative in evidence_item.get("hard_negatives", []):
        if object_id(negative) == NEW_GOLD_ID:
            repaired_negatives.append(
                negative_from_corpus(
                    corpus[OLD_GOLD_ID],
                    "same_year_related_but_wrong_evidence",
                )
            )
        else:
            repaired_negatives.append(negative)
    evidence_item["hard_negatives"] = repaired_negatives

    gold_ids = {object_id(item) for item in evidence_item["evidence"]}
    negative_ids = {object_id(item) for item in evidence_item["hard_negatives"]}
    if gold_ids & negative_ids:
        raise ValueError(f"Gold/negative overlap remains: {sorted(gold_ids & negative_ids)}")
    if len(evidence_item["hard_negatives"]) != 3:
        raise ValueError(f"Expected three hard negatives for {EVIDENCE_ID}")

    write_jsonl(BENCHMARK, rows)
    audit = {
        "source": str(BENCHMARK),
        "items_checked": 15,
        "question_text_repairs": len(QUESTION_REPAIRS) + 1,
        "gold_evidence_repairs": 1,
        "repairs": [
            {
                "question_id": MALFORMED_ID,
                "action": "question_text_repair",
                "old_question": OLD_QUESTION,
                "new_question": NEW_QUESTION,
                "answer_and_evidence_unchanged": True,
            },
            *text_repairs,
            {
                "question_id": EVIDENCE_ID,
                "action": "gold_evidence_repair",
                "old_gold_object_id": OLD_GOLD_ID,
                "new_gold_object_id": NEW_GOLD_ID,
                "question_and_answer_unchanged": True,
                "hard_negative_replacement": {
                    "removed": NEW_GOLD_ID,
                    "added": OLD_GOLD_ID,
                },
            },
        ],
        "post_repair": {
            "items": len(rows),
            "unique_question_ids": len(by_id),
            "gold_negative_overlap": False,
        },
    }
    AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
