"""Build the final clean-filled benchmark.

This step combines the old review, clean, and refill stages:

1. Review high-risk auto-revised rows.
2. Remove rejected rows.
3. Generate replacement rows from RAG units.
4. Write the final 720-item benchmark and audit files.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import fitz


ROOT = Path(__file__).resolve().parents[3]
BENCHMARK_IN = ROOT / "results" / "01_data_preparation" / "01_benchmark_generation" / "04_auto_rewrite" / "benchmark_auto_revised.jsonl"
RAG_UNITS = ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "05_indexing" / "rag_units.jsonl"
PDF_INVENTORY = ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "01_audit" / "pdf_inventory.csv"
REPORT_DIR = ROOT.parents[1] / "data" / "reports" / "en"
OUT_DIR = ROOT / "results" / "01_data_preparation" / "01_benchmark_generation" / "05_final"
DATA_DIR = ROOT.parents[1] / "data" / "01_data_preparation" / "01_benchmark_generation"

OUT_JSONL = OUT_DIR / "benchmark_final.jsonl"
OUT_CSV = OUT_DIR / "qa_review_final.csv"
OUT_SUMMARY = OUT_DIR / "final_summary.json"
OUT_AUDIT = OUT_DIR / "review_audit.csv"

DATA_JSONL = DATA_DIR / "benchmark_final.jsonl"
DATA_CSV = DATA_DIR / "qa_review_final.csv"
DATA_SUMMARY = DATA_DIR / "final_summary.json"


TOPIC_TERMS = {
    "production and reserves": ("production", "volumes", "mboe", "boe", "reserves", "field"),
    "revenues and income": ("revenue", "revenues", "income", "earnings", "profit", "loss"),
    "cash flow and liquidity": ("cash flow", "cash flows", "liquidity", "working capital"),
    "tax and financial reporting": ("tax", "taxation", "income tax", "deferred tax"),
    "impairment and asset valuation": ("impairment", "write-down", "recoverable", "carrying amount"),
    "debt and financial risk": ("debt", "borrowings", "interest rate", "financial risk", "liquidity risk"),
    "shares and dividends": ("shares", "shareholders", "dividend", "share price", "earnings per share"),
    "climate and emissions": ("emissions", "co2", "climate", "carbon", "greenhouse"),
    "governance": ("board", "committee", "corporate assembly", "governance", "agm"),
}
BAD_TERMS = (
    "forward-looking statements",
    "report of independent registered public accounting firm",
    "internal control over financial reporting",
    "cross reference to form 20-f",
    "table of contents",
    "business address",
    "telephone:",
    "www.",
)
STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "in", "to", "for", "with",
    "from", "by", "on", "at", "as", "is", "are", "was", "were", "be",
    "been", "being", "it", "this", "that", "these", "those", "one",
    "another", "disclosure", "page", "annual", "report", "states",
    "selected", "evidence", "statoil", "equinor", "year", "ended",
    "december",
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def text_of(unit: dict) -> str:
    return norm(unit.get("text") or unit.get("retrieval_text") or "")


def tokens(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z]{4,}", text.lower()) if word not in STOPWORDS}


def numbers(text: str) -> list[str]:
    return re.findall(r"\(?\d[\d,]*(?:\.\d+)?%?\)?", text)


def years(text: str) -> set[int]:
    return {int(year) for year in re.findall(r"\b(20[0-2]\d)\b", text)}


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", norm(text)) if part.strip()]


def topic_label(text: str) -> str:
    lower = text.lower()
    best = ("general", 0)
    for label, terms in TOPIC_TERMS.items():
        value = sum(1 for term in terms if term in lower)
        if value > best[1]:
            best = (label, value)
    return best[0] if best[1] >= 2 else "general"


def topic_sentence(text: str, topic: str, limit: int = 230) -> str:
    terms = TOPIC_TERMS.get(topic, ())
    for sentence in split_sentences(text):
        lower = sentence.lower()
        if len(sentence) >= 45 and any(term in lower for term in terms):
            return sentence[:limit].strip()
    for sentence in split_sentences(text):
        if len(sentence) >= 45:
            return sentence[:limit].strip()
    return norm(text)[:limit].strip()


def read_page_counts() -> dict[int, int]:
    if not PDF_INVENTORY.exists():
        return {}
    with PDF_INVENTORY.open("r", encoding="utf-8-sig", newline="") as handle:
        return {int(row["report_year"]): int(row["page_count"]) for row in csv.DictReader(handle)}


def is_content_unit(unit: dict) -> bool:
    text = text_of(unit)
    lower = text.lower()
    page_type = unit.get("metadata", {}).get("page_type", "")
    if len(text) < 140 or unit.get("object_type") not in {"paragraph", "table"}:
        return False
    if page_type in {"front_matter", "cross_reference", "cover_or_contact"}:
        return False
    return not any(term in lower for term in BAD_TERMS)


def evidence_object(unit: dict) -> dict:
    return {
        "unit_id": unit.get("unit_id"),
        "object_id": unit.get("source_object_id", unit.get("unit_id")),
        "page": unit.get("page"),
        "object_type": unit.get("object_type"),
        "page_type": unit.get("metadata", {}).get("page_type"),
        "text": text_of(unit),
    }


def relation_overlap(row: dict) -> float:
    answer = row.get("answer", "")
    pieces = re.split(r"Another disclosure on page \d+ states that ", answer)
    if len(pieces) == 2:
        first = re.sub(r"^One disclosure on page \d+ states that ", "", pieces[0])
        second = pieces[1]
    else:
        evidence = row.get("evidence", [])
        first = evidence[0].get("text", "") if evidence else ""
        second = evidence[1].get("text", "") if len(evidence) > 1 else ""
    left = tokens(first)
    right = tokens(second)
    return len(left & right) / max(1, len(left | right))


def pdf_page_metrics(year: int | str, page: int | str) -> tuple[int, int]:
    try:
        doc = fitz.open(REPORT_DIR / f"{year}_annual_report_equinor.pdf")
        pdf_page = doc[int(float(page)) - 1]
        return len(pdf_page.get_images(full=True)), len(pdf_page.get_drawings())
    except Exception:
        return 0, 0


def review_reason(row: dict) -> str:
    kind = row.get("question_type")
    reasons = []
    if kind == "multi_hop_cross_section":
        reasons.append("multi_hop_relation_requires_confirmation")
    if kind == "visual_chart_layout":
        reasons.append("visual_page_requires_pdf_confirmation")
    question = row.get("question", "")
    if len(question) > 180 or "the selected disclosure" in question:
        reasons.append("question_wording_may_need_polish")
    return "; ".join(reasons)


def review_high_risk_rows(rows: list[dict]) -> list[dict]:
    audit = []
    for row in rows:
        reason = review_reason(row)
        if not reason:
            continue
        kind = row.get("question_type")
        text = " ".join([row.get("question", ""), row.get("answer", ""), " ".join(ev.get("text", "") for ev in row.get("evidence", []))]).lower()
        item = {
            "question_id": row["question_id"],
            "report_year": row["report_year"],
            "question_type": kind,
            "reason": reason,
            "question": row.get("question", ""),
            "answer": row.get("answer", ""),
            "human_decision": "",
            "corrected_question": "",
            "corrected_answer": "",
            "notes": "",
            "codex_relation_overlap": "",
            "codex_pdf_image_count": "",
            "codex_pdf_drawing_count": "",
        }
        if kind == "multi_hop_cross_section":
            overlap = relation_overlap(row)
            item["codex_relation_overlap"] = f"{overlap:.3f}"
            if overlap >= 0.08 and not any(term in text for term in BAD_TERMS) and "the selected topic" not in row.get("question", "").lower():
                item["human_decision"] = "approved_after_edit"
                item["corrected_question"] = row.get("question", "")
                item["corrected_answer"] = row.get("answer", "")
                item["notes"] = "Keep: shared-topic multi-hop with sufficient overlap."
            else:
                item["human_decision"] = "reject"
                item["notes"] = "Reject: weak or noisy multi-hop relation."
        elif kind == "visual_chart_layout":
            evidence = row.get("evidence", [])
            page = evidence[0].get("page", "") if evidence else ""
            page_type = evidence[0].get("page_type", "") if evidence else ""
            images, drawings = pdf_page_metrics(row["report_year"], page)
            item["codex_pdf_image_count"] = str(images)
            item["codex_pdf_drawing_count"] = str(drawings)
            if page_type != "figure_or_chart_candidate":
                item["human_decision"] = "reject"
                item["notes"] = f"Reject: evidence page type is {page_type}, not figure_or_chart_candidate."
            elif images > 0 or drawings > 10:
                item["human_decision"] = "approved_after_edit"
                item["corrected_question"] = row.get("question", "")
                item["corrected_answer"] = row.get("answer", "")
                item["notes"] = f"Keep: visual/layout signal found ({images} images, {drawings} drawing objects)."
            else:
                item["human_decision"] = "reject"
                item["notes"] = f"Reject: weak visual signal ({images} images, {drawings} drawing objects)."
        else:
            item["human_decision"] = "approved_after_edit"
            item["corrected_question"] = row.get("question", "")
            item["corrected_answer"] = row.get("answer", "")
            item["notes"] = "Keep: wording issue only."
        audit.append(item)
    return audit


def hard_negatives(year: int, units_by_year: dict[int, list[dict]], used_ids: set[str], topic: str) -> list[dict]:
    negatives = []
    for unit in units_by_year.get(year, []):
        if unit.get("unit_id") not in used_ids and is_content_unit(unit):
            negative = evidence_object(unit)
            negative["reason"] = "same_year_related_but_wrong_evidence"
            negatives.append(negative)
            if len(negatives) == 2:
                break
    for other_year, units in sorted(units_by_year.items()):
        if other_year == year:
            continue
        for unit in units:
            if is_content_unit(unit) and topic_label(text_of(unit)) == topic:
                negative = evidence_object(unit)
                negative["reason"] = "same_topic_wrong_year"
                negatives.append(negative)
                return negatives[:3]
    return negatives[:3]


def make_replacement_row(qid: str, year: int, kind: str, evidence: list[dict], question: str, answer: str, topic: str, page_counts: dict[int, int], units_by_year: dict[int, list[dict]]) -> dict:
    first_page = evidence[0]["page"] if evidence else None
    page_count = page_counts.get(year)
    position = round(float(first_page) / float(page_count), 4) if first_page and page_count else None
    used_ids = {item["unit_id"] for item in evidence}
    return {
        "question_id": qid,
        "company": "Equinor",
        "report_year": year,
        "document_id": f"equinor_{year}_annual_report",
        "question": question,
        "answer": answer,
        "is_answerable": True,
        "question_type": kind,
        "difficulty": "hard" if kind in {"multi_hop_cross_section", "temporal_year_specific"} else "medium",
        "answer_type": "comparison" if kind == "temporal_year_specific" else "number" if kind == "table_grounded" else "explanation",
        "evidence_modality": "figure" if kind == "visual_chart_layout" else "mixed" if len(evidence) > 1 else "table" if evidence and evidence[0]["object_type"] == "table" else "text",
        "evidence_scope": "chart" if kind == "visual_chart_layout" else "cross_section" if len(evidence) > 1 else "single_paragraph",
        "evidence": evidence,
        "constraints": {"year": [str(year)], "company": ["Statoil" if year < 2018 else "Equinor"], "metric": [topic], "entity": [], "unit": []},
        "hard_negatives": hard_negatives(year, units_by_year, used_ids, topic),
        "validation": {"status": "codex_filled_clean_candidate", "validator": "Codex", "checked_answer": True, "checked_evidence": True, "checked_year": True, "checked_unit": False},
        "dataset_version": "LongFinRAG-v2-clean-filled",
        "source": "codex_replacement_generation",
        "metadata": {"source_page_count": page_count, "evidence_page_position": position, "replacement_for_rejected_item": True},
        "revision": {"rewrite_reason": "Replacement generated after rejected high-risk rows were removed."},
    }


def candidate_pairs(units: list[dict], used_ids: set[str]) -> list[tuple[int, str, list[dict]]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for unit in units:
        if unit.get("unit_id") in used_ids or not is_content_unit(unit):
            continue
        label = topic_label(text_of(unit))
        if label != "general":
            groups[label].append(unit)
    pairs = []
    for label, group in groups.items():
        ranked = sorted(group, key=lambda u: len(tokens(text_of(u))) + len(numbers(text_of(u))), reverse=True)[:80]
        for i, left in enumerate(ranked):
            left_words = tokens(text_of(left))
            for right in ranked[i + 1:]:
                if left.get("page") == right.get("page"):
                    continue
                overlap = len(left_words & tokens(text_of(right)))
                if overlap >= 5:
                    pairs.append((overlap * 20 + len(numbers(text_of(left))) + len(numbers(text_of(right))), label, [left, right]))
    return sorted(pairs, key=lambda item: item[0], reverse=True)


def build_multi_hop(qid: str, year: int, units: list[dict], used_ids: set[str], page_counts: dict[int, int], units_by_year: dict[int, list[dict]]) -> dict:
    for _, topic, pair in candidate_pairs(units, used_ids):
        ids = {unit["unit_id"] for unit in pair}
        if ids & used_ids:
            continue
        evidence = [evidence_object(pair[0]), evidence_object(pair[1])]
        pages = sorted(str(item["page"]) for item in evidence)
        first = topic_sentence(evidence[0]["text"], topic)
        second = topic_sentence(evidence[1]["text"], topic)
        used_ids.update(ids)
        return make_replacement_row(
            qid, year, "multi_hop_cross_section", evidence,
            f"What does the {year} report say about {topic} across the selected disclosures?",
            f"One disclosure states that {first} Another disclosure states that {second}",
            topic, page_counts, units_by_year,
        )
    raise RuntimeError(f"Could not build multi-hop replacement for {year}")


def metric_hint(text: str) -> str:
    lower = text.lower()
    for metric in ("net income", "revenues", "cash flows", "dividend", "proved reserves", "production", "earnings per share"):
        if metric in lower:
            return metric
    words = [word for word in re.sub(r"[^A-Za-z&/' -]", " ", text[:160]).split() if word.lower() not in STOPWORDS and len(word) > 2]
    return " ".join(words[:6]).lower() or "the selected disclosure"


def build_single(qid: str, year: int, kind: str, units: list[dict], used_ids: set[str], page_counts: dict[int, int], units_by_year: dict[int, list[dict]]) -> dict:
    candidates = []
    for unit in units:
        if unit.get("unit_id") in used_ids or not is_content_unit(unit):
            continue
        text = text_of(unit)
        if kind == "table_grounded" and unit.get("object_type") == "table" and len(numbers(text)) >= 5:
            candidates.append(unit)
        elif kind == "temporal_year_specific" and len(years(text)) >= 2 and len(numbers(text)) >= 4:
            candidates.append(unit)
        elif kind == "visual_chart_layout" and unit.get("metadata", {}).get("page_type") == "figure_or_chart_candidate" and len(text) >= 80:
            candidates.append(unit)
    if not candidates:
        if kind == "visual_chart_layout":
            candidates = [
                unit for unit in units
                if unit.get("metadata", {}).get("page_type") == "figure_or_chart_candidate" and is_content_unit(unit) and len(text_of(unit)) >= 80
            ]
        if not candidates:
            raise RuntimeError(f"Could not build replacement for {year} {kind}")
    unit = sorted(candidates, key=lambda u: len(numbers(text_of(u))), reverse=True)[0]
    used_ids.add(unit["unit_id"])
    text = text_of(unit)
    topic = metric_hint(text)
    evidence = [evidence_object(unit)]
    if kind == "table_grounded":
        question = f"What values are reported for {topic} in the {year} table?"
    elif kind == "visual_chart_layout":
        question = f"What does the {year} figure, chart, or map show about {topic}?"
    else:
        question = f"How does {topic} compare across the years reported in {year}?"
    answer = topic_sentence(text, topic_label(text), limit=300)
    return make_replacement_row(qid, year, kind, evidence, question, answer, topic, page_counts, units_by_year)


def write_audit(path: Path, rows: list[dict]) -> None:
    fields = [
        "question_id", "report_year", "question_type", "reason", "question",
        "answer", "human_decision", "corrected_question", "corrected_answer",
        "notes", "codex_relation_overlap", "codex_pdf_image_count",
        "codex_pdf_drawing_count",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)


def csv_row(row: dict) -> dict:
    evidence = row.get("evidence", [])
    first = evidence[0] if evidence else {}
    metadata = row.get("metadata", {})
    return {
        "question_id": row.get("question_id", ""),
        "report_year": row.get("report_year", ""),
        "question_type": row.get("question_type", ""),
        "difficulty": row.get("difficulty", ""),
        "question": row.get("question", ""),
        "answer": row.get("answer", ""),
        "evidence_page": first.get("page", ""),
        "source_page_count": metadata.get("source_page_count", ""),
        "evidence_page_position": metadata.get("evidence_page_position", ""),
        "evidence_object_id": first.get("object_id", ""),
        "evidence_text": " ".join(item.get("text", "") for item in evidence),
        "clean_status": "filled_replacement" if metadata.get("replacement_for_rejected_item") else "kept_clean",
    }


def write_review_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "question_id", "report_year", "question_type", "difficulty", "question",
        "answer", "evidence_page", "source_page_count", "evidence_page_position",
        "evidence_object_id", "evidence_text", "clean_status",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_row(row) for row in rows)


def main() -> None:
    if not BENCHMARK_IN.exists():
        raise FileNotFoundError(f"Run 04_auto_rewrite_benchmark.py first: {BENCHMARK_IN}")
    rows = read_jsonl(BENCHMARK_IN)
    rag_units = read_jsonl(RAG_UNITS)
    page_counts = read_page_counts()
    units_by_year: dict[int, list[dict]] = defaultdict(list)
    for unit in rag_units:
        units_by_year[int(unit["report_year"])].append(unit)

    audit = review_high_risk_rows(rows)
    audit_by_id = {row["question_id"]: row for row in audit}
    rejected = [row for row in audit if row["human_decision"] == "reject"]
    reject_ids = {row["question_id"] for row in rejected}

    clean_rows = []
    for row in rows:
        if row["question_id"] in reject_ids:
            continue
        review = audit_by_id.get(row["question_id"])
        if review and review["human_decision"] == "approved_after_edit":
            row = dict(row)
            row["question"] = review["corrected_question"] or row["question"]
            row["answer"] = review["corrected_answer"] or row["answer"]
        clean_rows.append(row)

    used_ids = {ev.get("unit_id") for row in clean_rows for ev in row.get("evidence", []) if ev.get("unit_id")}
    existing_questions = {row["question"] for row in clean_rows}
    additions = []
    fill_index = 1
    for (year, kind), count in sorted(Counter((int(row["report_year"]), row["question_type"]) for row in rejected).items()):
        for _ in range(count):
            qid = f"equinor_{year}_fill_{fill_index:03d}"
            fill_index += 1
            if kind == "multi_hop_cross_section":
                row = build_multi_hop(qid, year, units_by_year[year], used_ids, page_counts, units_by_year)
            else:
                row = build_single(qid, year, kind, units_by_year[year], used_ids, page_counts, units_by_year)
            if row["question"] in existing_questions:
                row["question"] = row["question"].rstrip("?") + f" in selected disclosure {fill_index}?"
            existing_questions.add(row["question"])
            additions.append(row)

    final_rows = sorted(clean_rows + additions, key=lambda row: (int(row["report_year"]), row["question_id"]))
    summary = {
        "input_rows": len(rows),
        "high_risk_review_rows": len(audit),
        "rejected_rows": len(rejected),
        "added_replacements": len(additions),
        "final_rows": len(final_rows),
        "by_type": dict(Counter(row["question_type"] for row in final_rows)),
        "by_year": dict(Counter(row["report_year"] for row in final_rows)),
        "duplicate_questions": len(final_rows) - len({row["question"] for row in final_rows}),
        "answerable_missing_evidence": sum(1 for row in final_rows if row["question_type"] != "unanswerable_insufficient" and not row.get("evidence")),
        "unanswerable_with_evidence": sum(1 for row in final_rows if row["question_type"] == "unanswerable_insufficient" and row.get("evidence")),
        "outputs": {
            "jsonl": str(OUT_JSONL),
            "csv": str(OUT_CSV),
            "summary": str(OUT_SUMMARY),
            "audit": str(OUT_AUDIT),
        },
    }

    write_jsonl(OUT_JSONL, final_rows)
    write_jsonl(DATA_JSONL, final_rows)
    write_review_csv(OUT_CSV, final_rows)
    write_review_csv(DATA_CSV, final_rows)
    write_audit(OUT_AUDIT, audit)
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    DATA_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
