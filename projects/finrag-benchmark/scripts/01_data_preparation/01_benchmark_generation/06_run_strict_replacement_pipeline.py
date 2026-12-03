"""Merge the clean benchmark and manually reviewed strict replacements.

Inputs
------
results/.../08_strict_gold_replacement/benchmark_clean_521.jsonl
results/.../08_strict_gold_replacement/strict_replacement_simple_checked_filled.csv
results/.../08_strict_gold_replacement/strict_replacement_multihop_checked_filled.csv
data/.../05_indexing/rag_units.jsonl

Output
-------
results/.../08_strict_gold_replacement/benchmark_gold_720.jsonl

The reviewed CSV files are data inputs. This script does not regenerate review
decisions and does not delete any intermediate or annotation files.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
STRICT_DIR = ROOT / "results" / "01_data_preparation" / "01_benchmark_generation" / "08_strict_gold_replacement"
RAG_UNITS = ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "05_indexing" / "rag_units.jsonl"
CLEAN_IN = STRICT_DIR / "benchmark_clean_521.jsonl"
SIMPLE_IN = STRICT_DIR / "strict_replacement_simple_checked_filled.csv"
MULTIHOP_IN = STRICT_DIR / "strict_replacement_multihop_checked_filled.csv"
GOLD_OUT = STRICT_DIR / "benchmark_gold_720.jsonl"


ANSWER_TYPE = {
    "text_direct_factual": "span",
    "numerical_extraction": "number",
    "definition_policy": "explanation",
    "causal_explanatory": "explanation",
    "temporal_year_specific": "comparison",
    "table_grounded": "number",
    "multi_hop_cross_section": "explanation",
    "visual_chart_layout": "span",
    "unanswerable_insufficient": "unanswerable",
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\u00a0", " ")).strip()


def evidence_maps() -> tuple[dict[str, dict], dict[str, dict]]:
    by_unit = {}
    by_object = {}
    for unit in read_jsonl(RAG_UNITS):
        by_unit[str(unit["unit_id"])] = unit
        by_object[str(unit.get("source_object_id") or unit["unit_id"])] = unit
    return by_unit, by_object


def evidence_from_review_row(row: dict, by_unit: dict[str, dict], by_object: dict[str, dict]) -> list[dict]:
    object_ids = [part.strip() for part in row["evidence_object_id"].split(";") if part.strip()]
    pages = [part.strip() for part in row["evidence_page"].split(";") if part.strip()]
    texts = [part.strip() for part in row["evidence_text"].split("\n\n") if part.strip()]
    evidence = []
    for index, object_id in enumerate(object_ids):
        unit = by_object.get(object_id) or by_unit.get(object_id) or {}
        page_raw = pages[index] if index < len(pages) else unit.get("page", "")
        try:
            page = int(page_raw)
        except (TypeError, ValueError):
            page = unit.get("page")
        evidence.append({
            "unit_id": unit.get("unit_id", object_id),
            "object_id": object_id,
            "page": page,
            "object_type": unit.get("object_type", ""),
            "page_type": unit.get("metadata", {}).get("page_type", ""),
            "text": texts[index] if index < len(texts) else norm(unit.get("text", "")),
        })
    return evidence


def replacement_row(row: dict, by_unit: dict[str, dict], by_object: dict[str, dict]) -> dict:
    question_type = row["question_type"]
    evidence = evidence_from_review_row(row, by_unit, by_object)
    question = norm(row.get("corrected_question") or row["question"])
    answer = norm(row.get("corrected_answer") or row["answer"])
    report_year = int(row["report_year"])
    is_multihop = question_type == "multi_hop_cross_section"
    is_table = question_type == "table_grounded"
    is_visual = question_type == "visual_chart_layout"
    return {
        "question_id": row["question_id"],
        "company": "Equinor",
        "report_year": report_year,
        "document_id": f"equinor_{report_year}_annual_report",
        "question": question,
        "answer": answer,
        "is_answerable": True,
        "question_type": question_type,
        "difficulty": "hard" if is_multihop or question_type == "temporal_year_specific" else "medium",
        "answer_type": ANSWER_TYPE.get(question_type, "span"),
        "evidence_modality": "mixed" if is_multihop else "figure" if is_visual else "table" if is_table else "text",
        "evidence_scope": "cross_section" if is_multihop else "chart" if is_visual else "table_row" if is_table else "single_paragraph",
        "evidence": evidence,
        "constraints": {
            "year": [str(report_year)],
            "company": ["Equinor"],
        },
        "hard_negatives": [],
        "validation": {
            "status": row["review_status"],
            "validator": row.get("validator") or "reviewer",
            "notes": row.get("validator_notes", ""),
        },
        "dataset_version": "v2-strict-gold-candidate",
        "source": "strict_replacement_checked_filled",
        "metadata": {
            "replacement": True,
            "strict_replacement": True,
        },
        "revision": {
            "kind": "strict_replacement_filled",
            "review_status": row["review_status"],
        },
    }


def build_gold() -> None:
    print("Merge clean rows and reviewed strict replacements", flush=True)
    clean = read_jsonl(CLEAN_IN)
    by_unit, by_object = evidence_maps()
    simple = read_csv(SIMPLE_IN)
    multihop = read_csv(MULTIHOP_IN)
    replacements = [replacement_row(row, by_unit, by_object) for row in simple + multihop]
    rows = clean + replacements

    expected_counts = {
        "text_direct_factual": 90,
        "numerical_extraction": 90,
        "definition_policy": 60,
        "causal_explanatory": 75,
        "temporal_year_specific": 75,
        "table_grounded": 90,
        "multi_hop_cross_section": 90,
        "visual_chart_layout": 90,
        "unanswerable_insufficient": 60,
    }
    issues = []
    ids = [row["question_id"] for row in rows]
    questions = [norm(row["question"]).lower() for row in rows]
    answers = [norm(row["answer"]).lower() for row in rows]
    counts = Counter(row["question_type"] for row in rows)
    if len(rows) != 720:
        issues.append(f"row count {len(rows)} != 720")
    if counts != expected_counts:
        issues.append(f"type counts mismatch: {dict(sorted(counts.items()))}")
    if len(ids) != len(set(ids)):
        issues.append("duplicate question_id")
    if len(questions) != len(set(questions)):
        issues.append("duplicate question")
    duplicate_answer_count = len(answers) - len(set(answers))
    for row in rows:
        if row["is_answerable"] and not row.get("evidence"):
            issues.append(f"{row['question_id']}: answerable row has empty evidence")
        if row["question_type"] == "multi_hop_cross_section":
            pages = {e.get("page") for e in row.get("evidence", [])}
            if len(row.get("evidence", [])) < 2 or len(pages) < 2:
                issues.append(f"{row['question_id']}: weak multi-hop evidence")
        if row["question_type"] == "visual_chart_layout":
            if not row.get("evidence"):
                issues.append(f"{row['question_id']}: visual row has no evidence")
        if row["question_type"] in {"numerical_extraction", "table_grounded"} and not re.search(r"\d", row["answer"]):
            issues.append(f"{row['question_id']}: numeric/table answer has no digit")
    if issues:
        raise RuntimeError("\n".join(issues[:50]))

    write_jsonl(GOLD_OUT, rows)
    print(f"Wrote {len(rows)} rows to {GOLD_OUT}", flush=True)
    print("Final type counts:", dict(sorted(counts.items())), flush=True)
    print(
        "Final checks: duplicate ids=0, duplicate questions=0, structural issues=0; "
        f"duplicate answers warning={duplicate_answer_count}",
        flush=True,
    )


def main() -> None:
    build_gold()
    print("Strict replacement merge complete.", flush=True)


if __name__ == "__main__":
    main()
