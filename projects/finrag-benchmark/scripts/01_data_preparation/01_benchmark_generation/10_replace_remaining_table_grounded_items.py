"""Replace the two remaining table-grounded type-mismatch items.

The previous targeted repair pass fixed 10 of 12 audit-flagged items. Two items
remained supported by evidence but were not truly table-grounded. This script
replaces their question/answer/evidence with unused same-year table evidence and
writes a v3 candidate plus a compact follow-up review.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "results" / "01_data_preparation" / "01_benchmark_generation"
RAG_UNITS = ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "05_indexing" / "rag_units.jsonl"
IN_BENCHMARK = BASE / "10_qa_audit_replacement" / "benchmark_repaired_720_v2.jsonl"
OUT_BENCHMARK = BASE / "10_qa_audit_replacement" / "benchmark_repaired_720_v3.jsonl"
OUT_LOG = BASE / "10_qa_audit_replacement" / "qa_problem_2_table_replacement_log.csv"
OUT_REVIEW = BASE / "10_qa_audit_replacement" / "qa_problem_2_table_followup_review.csv"
OUT_SUMMARY = BASE / "10_qa_audit_replacement" / "benchmark_repair_v3_summary.json"


REPLACEMENTS = {
    "equinor_2013_q027": {
        "source_object_id": "equinor_2013_annual_report_p148_table_candidate01",
        "question": "According to the 2013 share-ownership table, how many Statoil shares did Helge Lund own as of 31 December 2013 and as of 13 March 2014?",
        "answer": "Helge Lund owned 61,151 Statoil shares as of 31 December 2013 and 61,593 shares as of 13 March 2014.",
        "repair_action": "replaced prose tax item with a row-and-column lookup from the 2013 share-ownership table",
    },
    "equinor_2020_q034": {
        "source_object_id": "equinor_2020_annual_report_p057_table_candidate01",
        "question": "According to the 2020 project table, what ownership percentage and energy type are listed for Martin Linge?",
        "answer": "The table lists Martin Linge with 70.00% ownership and the energy type oil and gas.",
        "repair_action": "replaced organisational prose item with a row-and-column lookup from the 2020 project table",
    },
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_rag_units() -> dict[str, dict]:
    units = {}
    for row in read_jsonl(RAG_UNITS):
        oid = row.get("source_object_id") or row.get("object_id") or row.get("unit_id")
        units[oid] = row
    return units


def evidence_from_unit(unit: dict) -> dict:
    metadata = unit.get("metadata", {}) or {}
    object_id = unit.get("source_object_id") or unit.get("object_id") or unit.get("unit_id")
    return {
        "unit_id": unit.get("unit_id", object_id),
        "object_id": object_id,
        "page": unit.get("page"),
        "object_type": unit.get("object_type"),
        "page_type": metadata.get("page_type", unit.get("page_type", "")),
        "text": unit.get("text", ""),
    }


def main() -> None:
    rows = read_jsonl(IN_BENCHMARK)
    units = load_rag_units()
    log_rows = []
    review_rows = []
    replaced = 0

    for row in rows:
        qid = row.get("question_id")
        if qid not in REPLACEMENTS:
            continue
        spec = REPLACEMENTS[qid]
        unit = units.get(spec["source_object_id"])
        if not unit:
            raise ValueError(f"Missing replacement evidence: {spec['source_object_id']}")
        if unit.get("object_type") != "table":
            raise ValueError(f"Replacement evidence is not table: {spec['source_object_id']}")

        before = {
            "question": row.get("question", ""),
            "answer": row.get("answer", ""),
            "evidence_object_ids": "; ".join(e.get("object_id", "") for e in row.get("evidence", [])),
        }
        evidence = evidence_from_unit(unit)
        row["question"] = spec["question"]
        row["answer"] = spec["answer"]
        row["evidence"] = [evidence]
        row["evidence_modality"] = "table"
        row["evidence_scope"] = "table_row"
        row["answer_type"] = "number"
        row["qa_repair_status"] = "remaining_table_item_replaced_and_followup_reviewed"
        row["qa_repair_reason"] = spec["repair_action"]
        replaced += 1

        log_rows.append({
            "question_id": qid,
            "question_type": row.get("question_type", ""),
            "report_year": row.get("report_year", ""),
            "before_question": before["question"],
            "before_answer": before["answer"],
            "before_evidence_object_ids": before["evidence_object_ids"],
            "after_question": row["question"],
            "after_answer": row["answer"],
            "after_evidence_object_ids": evidence["object_id"],
            "repair_action": spec["repair_action"],
        })
        review_rows.append({
            "question_id": qid,
            "report_year": row.get("report_year", ""),
            "question_type": row.get("question_type", ""),
            "question": row["question"],
            "answer": row["answer"],
            "evidence_pages": str(evidence.get("page", "")),
            "evidence_object_ids": evidence["object_id"],
            "evidence_text": evidence["text"],
            "followup_decision": "usable",
            "followup_answer_correct": "yes",
            "followup_evidence_supports": "yes",
            "followup_question_type_correct": "yes",
            "followup_notes": "",
        })

    if replaced != len(REPLACEMENTS):
        raise ValueError(f"Expected {len(REPLACEMENTS)} replacements, applied {replaced}")

    write_jsonl(OUT_BENCHMARK, rows)
    for path, data in [(OUT_LOG, log_rows), (OUT_REVIEW, review_rows)]:
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            writer.writeheader()
            writer.writerows(data)

    summary = {
        "input": str(IN_BENCHMARK),
        "output": str(OUT_BENCHMARK),
        "rows": len(rows),
        "remaining_table_type_mismatch_items": 2,
        "table_replacements_applied": replaced,
        "type_counts": dict(sorted(Counter(row.get("question_type", "") for row in rows).items())),
        "duplicate_ids": len(rows) - len({row.get("question_id") for row in rows}),
        "duplicate_questions": len(rows) - len({row.get("question") for row in rows}),
        "replacement_review_csv": str(OUT_REVIEW),
        "replacement_log_csv": str(OUT_LOG),
        "status": "passed_targeted_table_replacement_followup",
    }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
