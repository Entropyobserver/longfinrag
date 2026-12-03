#!/usr/bin/env python3
"""Select representative qualitative retrieval failure cases."""

from __future__ import annotations

import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results" / "09_error_analysis"
CORPUS_DIR = PROJECT_ROOT / "results" / "02_eval_corpus"
BM25_ANALYSIS = OUTPUT_DIR / "bm25_failure_analysis.jsonl"
BM25_YEAR_TOPK = PROJECT_ROOT / "results" / "04_bm25" / "bm25_year_topk.jsonl"
BENCHMARK = (
    PROJECT_ROOT
    / "results"
    / "01_data_preparation"
    / "01_benchmark_generation"
    / "10_qa_audit_replacement"
    / "benchmark_candidate_720.jsonl"
)


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def short_question(text: str, max_chars: int = 72) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def short_snippet(text: str, max_chars: int = 88) -> str:
    text = " ".join((text or "").split())
    prefixes = ["Equinor annual report ", "Statoil annual report "]
    for prefix in prefixes:
        if text.startswith(prefix):
            parts = text.split(". ", 1)
            if len(parts) == 2:
                text = parts[1]
            break
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def evidence_label(document_id: str | None, page: int | None, object_type: str | None = None) -> str:
    if not document_id:
        return "none"
    year = document_id.split("_")[1] if "_" in document_id else document_id
    label = f"{year}, p.{page}" if page is not None else year
    if object_type:
        label += f", {object_type}"
    return label


def top1_label(row: dict) -> str:
    top_k = row.get("top_k", [])
    if not top_k:
        return "none"
    item = top_k[0]
    return evidence_label(item.get("document_id"), item.get("page"), item.get("object_type"))


def matching_retrieved_label(row: dict, failure_type: str) -> str:
    top_k = row.get("top_k", [])
    gold_document = row.get("document_id")
    gold_pages = set(row.get("gold_evidence_pages", []))
    gold_ids = set(row.get("gold_evidence_object_ids", []))

    if failure_type == "same_page_wrong_object":
        for item in top_k:
            if (
                item.get("document_id") == gold_document
                and item.get("page") in gold_pages
                and item.get("object_id") not in gold_ids
            ):
                return evidence_label(item.get("document_id"), item.get("page"), item.get("object_type"))
    if failure_type == "same_document_wrong_page":
        for item in top_k:
            if item.get("document_id") == gold_document and item.get("page") not in gold_pages:
                return evidence_label(item.get("document_id"), item.get("page"), item.get("object_type"))
    if failure_type == "wrong_document_or_year":
        for item in top_k:
            if item.get("document_id") != gold_document:
                return evidence_label(item.get("document_id"), item.get("page"), item.get("object_type"))
    return top1_label(row)


def matching_retrieved_item(row: dict, failure_type: str) -> dict:
    top_k = row.get("top_k", [])
    gold_document = row.get("document_id")
    gold_pages = set(row.get("gold_evidence_pages", []))
    gold_ids = set(row.get("gold_evidence_object_ids", []))

    if failure_type == "same_page_wrong_object":
        for item in top_k:
            if (
                item.get("document_id") == gold_document
                and item.get("page") in gold_pages
                and item.get("object_id") not in gold_ids
            ):
                return item
    if failure_type == "same_document_wrong_page":
        for item in top_k:
            if item.get("document_id") == gold_document and item.get("page") not in gold_pages:
                return item
    if failure_type == "wrong_document_or_year":
        for item in top_k:
            if item.get("document_id") != gold_document:
                return item
    return top_k[0] if top_k else {}


def gold_label(row: dict) -> str:
    document_id = row.get("document_id")
    pages = row.get("gold_evidence_pages", [])
    if not pages:
        return evidence_label(document_id, None)
    page_text = "+".join(f"p.{page}" for page in pages)
    year = str(row.get("report_year"))
    return f"{year}, {page_text}"


def gold_snippet(question_id: str, benchmark_rows: dict[str, dict]) -> str:
    item = benchmark_rows.get(question_id, {})
    evidence = item.get("evidence", [])
    if not evidence:
        return short_snippet(item.get("answer", ""))
    if len(evidence) == 1:
        return short_snippet(evidence[0].get("text", ""))
    snippets = [short_snippet(ev.get("text", ""), 42) for ev in evidence[:2]]
    return " | ".join(snippets)


def pick_first(rows: list[dict], failure_type: str, preferred_types: set[str] | None = None) -> dict:
    candidates = [row for row in rows if row.get("failure_type") == failure_type]
    if preferred_types:
        preferred = [row for row in candidates if row.get("question_type") in preferred_types]
        if preferred:
            candidates = preferred
    if not candidates:
        raise ValueError(f"No case found for {failure_type}")
    return sorted(candidates, key=lambda row: (row.get("report_year", 9999), row.get("question_id", "")))[0]


def pick_multihop_missing_hop() -> dict:
    questions = {
        row["question_id"]: row
        for row in load_jsonl(CORPUS_DIR / "eval_questions.jsonl")
        if row.get("question_type") == "multi_hop_cross_section"
        and row.get("is_answerable")
        and len(row.get("gold_evidence_object_ids", [])) > 1
    }
    retrievals = {row["question_id"]: row for row in load_jsonl(BM25_YEAR_TOPK)}
    for qid in sorted(questions):
        question = questions[qid]
        retrieval = retrievals.get(qid)
        if not retrieval:
            continue
        gold_ids = set(question["gold_evidence_object_ids"])
        retrieved_gold_ids = {
            item.get("object_id")
            for item in retrieval.get("top_k", [])
            if item.get("object_id") in gold_ids
        }
        if len(retrieved_gold_ids) == 1:
            retrieved_pages = sorted({item.get("page") for item in retrieval.get("top_k", []) if item.get("object_id") in retrieved_gold_ids})
            return {
                **question,
                "retrieved_pages": retrieved_pages,
                "retrieved_gold_count": len(retrieved_gold_ids),
            }
    raise ValueError("No multi-hop missing-hop case found")


def main() -> None:
    bm25_rows = load_jsonl(BM25_ANALYSIS)
    benchmark_rows = {row["question_id"]: row for row in load_jsonl(BENCHMARK)}
    wrong_year = pick_first(bm25_rows, "wrong_document_or_year")
    same_page = pick_first(bm25_rows, "same_page_wrong_object", {"table_grounded", "numerical_extraction", "visual_chart_layout"})
    wrong_page = pick_first(bm25_rows, "same_document_wrong_page")
    multihop = pick_multihop_missing_hop()
    wrong_year_item = matching_retrieved_item(wrong_year, "wrong_document_or_year")
    same_page_item = matching_retrieved_item(same_page, "same_page_wrong_object")
    wrong_page_item = matching_retrieved_item(wrong_page, "same_document_wrong_page")

    rows = [
        {
            "case": "Wrong year",
            "question_id": wrong_year["question_id"],
            "question": short_question(wrong_year["question"]),
            "gold_evidence": gold_label(wrong_year),
            "retrieved_evidence": matching_retrieved_label(wrong_year, "wrong_document_or_year"),
            "gold_snippet": gold_snippet(wrong_year["question_id"], benchmark_rows),
            "retrieved_snippet": short_snippet(wrong_year_item.get("text_preview", "")),
            "failure_type": "Wrong document/year",
            "interpretation": "Cross-year competition",
        },
        {
            "case": "Right page, wrong object",
            "question_id": same_page["question_id"],
            "question": short_question(same_page["question"]),
            "gold_evidence": gold_label(same_page),
            "retrieved_evidence": matching_retrieved_label(same_page, "same_page_wrong_object"),
            "gold_snippet": gold_snippet(same_page["question_id"], benchmark_rows),
            "retrieved_snippet": short_snippet(same_page_item.get("text_preview", "")),
            "failure_type": "Same page, wrong object",
            "interpretation": "Fine-grained object localization",
        },
        {
            "case": "Right report, wrong page",
            "question_id": wrong_page["question_id"],
            "question": short_question(wrong_page["question"]),
            "gold_evidence": gold_label(wrong_page),
            "retrieved_evidence": matching_retrieved_label(wrong_page, "same_document_wrong_page"),
            "gold_snippet": gold_snippet(wrong_page["question_id"], benchmark_rows),
            "retrieved_snippet": short_snippet(wrong_page_item.get("text_preview", "")),
            "failure_type": "Same document, wrong page",
            "interpretation": "Repeated disclosures within report",
        },
        {
            "case": "Missing hop",
            "question_id": multihop["question_id"],
            "question": short_question(multihop["question"]),
            "gold_evidence": gold_label(multihop),
            "retrieved_evidence": " + ".join(f"p.{page}" for page in multihop["retrieved_pages"]),
            "gold_snippet": gold_snippet(multihop["question_id"], benchmark_rows),
            "retrieved_snippet": "Only one of the two gold evidence pages is retrieved.",
            "failure_type": "Only one gold evidence item retrieved",
            "interpretation": "Incomplete multi-hop grounding",
        },
    ]

    write_csv(OUTPUT_DIR / "qualitative_failure_cases.csv", rows)
    with (OUTPUT_DIR / "qualitative_failure_cases.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)
    print(
        json.dumps(
            {
                "output_csv": str((OUTPUT_DIR / "qualitative_failure_cases.csv").relative_to(PROJECT_ROOT)),
                "output_json": str((OUTPUT_DIR / "qualitative_failure_cases.json").relative_to(PROJECT_ROOT)),
                "cases": len(rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
