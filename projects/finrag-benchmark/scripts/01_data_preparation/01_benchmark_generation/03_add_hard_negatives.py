"""Add hard negatives and validate the QA draft."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
IN = ROOT / "results" / "01_data_preparation" / "01_benchmark_generation" / "02_qa_draft" / "qa_draft.jsonl"
RAG_UNITS = ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "05_indexing" / "rag_units.jsonl"
SELECTION_SUMMARY = ROOT / "results" / "01_data_preparation" / "01_benchmark_generation" / "01_evidence_selection" / "evidence_selection_summary.json"
OUT_DIR = ROOT / "results" / "01_data_preparation" / "01_benchmark_generation" / "03_hard_negatives"
OUT = OUT_DIR / "qa_with_hard_negatives.jsonl"
SUMMARY = OUT_DIR / "hard_negative_summary.json"


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def text_tokens(text: str) -> set[str]:
    stop = {"the", "and", "for", "with", "from", "that", "this", "statoil", "equinor", "annual", "report"}
    return {word for word in re.findall(r"[a-z]{4,}", text.lower()) if word not in stop}


def compact_negative(unit: dict, reason: str) -> dict:
    return {
        "object_id": unit.get("source_object_id", unit.get("unit_id")),
        "unit_id": unit.get("unit_id"),
        "page": unit.get("page"),
        "reason": reason,
        "text": unit.get("retrieval_text") or unit.get("text", ""),
    }


def add_hard_negatives(rows: list[dict], units: list[dict]) -> list[dict]:
    by_year: dict[int, list[dict]] = {}
    for unit in units:
        by_year.setdefault(int(unit["report_year"]), []).append(unit)

    for row in rows:
        if not row.get("is_answerable"):
            row["hard_negatives"] = []
            continue

        year = int(row["report_year"])
        evidence_ids = {item.get("unit_id") for item in row.get("evidence", [])}
        query_tokens = text_tokens(row.get("question", "") + " " + row.get("answer", ""))
        negatives = []

        same_year = []
        for unit in by_year.get(year, []):
            if unit.get("unit_id") in evidence_ids:
                continue
            text = unit.get("retrieval_text") or unit.get("text", "")
            overlap = len(query_tokens & text_tokens(text))
            same_year.append((overlap, unit))
        for _, unit in sorted(same_year, key=lambda item: item[0], reverse=True)[:2]:
            negatives.append(compact_negative(unit, "same_year_related_but_wrong_evidence"))

        cross_year = []
        for other_year, candidates in by_year.items():
            if other_year == year:
                continue
            for unit in candidates[:300]:
                text = unit.get("retrieval_text") or unit.get("text", "")
                overlap = len(query_tokens & text_tokens(text))
                if overlap:
                    cross_year.append((overlap, unit))
        if cross_year:
            negatives.append(compact_negative(sorted(cross_year, key=lambda item: item[0], reverse=True)[0][1], "same_topic_wrong_year"))

        row["hard_negatives"] = negatives[:3]
    return rows


def validate(rows: list[dict]) -> dict:
    expected = json.loads(SELECTION_SUMMARY.read_text(encoding="utf-8"))
    errors = []
    by_year = Counter(row["report_year"] for row in rows)
    by_type = Counter(row["question_type"] for row in rows)
    if len(rows) != expected["target_total"]:
        errors.append({"type": "total", "expected": expected["target_total"], "actual": len(rows)})
    for year, value in expected["year_quotas"].items():
        if by_year[int(year)] != value:
            errors.append({"type": "year", "year": year, "expected": value, "actual": by_year[int(year)]})
    for kind, value in expected["type_quotas"].items():
        if by_type[kind] != value:
            errors.append({"type": "question_type", "question_type": kind, "expected": value, "actual": by_type[kind]})
    missing_hard_negatives = sum(
        1 for row in rows
        if row.get("is_answerable") and len(row.get("hard_negatives", [])) < 2
    )
    return {
        "rows": len(rows),
        "by_year": dict(sorted(by_year.items())),
        "by_type": dict(sorted(by_type.items())),
        "validation_errors": errors,
        "missing_hard_negatives": missing_hard_negatives,
        "is_valid": not errors and missing_hard_negatives == 0,
    }


def main() -> None:
    if not IN.exists():
        raise FileNotFoundError(f"Run 02_generate_qa_draft.py first: {IN}")
    rows = add_hard_negatives(read_jsonl(IN), read_jsonl(RAG_UNITS))
    write_jsonl(OUT, rows)
    summary = validate(rows)
    summary["outputs"] = {"jsonl": str(OUT), "summary": str(SUMMARY)}
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
