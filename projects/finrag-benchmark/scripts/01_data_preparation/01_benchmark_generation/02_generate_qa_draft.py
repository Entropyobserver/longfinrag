"""Generate rule-based QA drafts from selected evidence units."""

from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
IN = ROOT / "results" / "01_data_preparation" / "01_benchmark_generation" / "01_evidence_selection" / "selected_evidence_units.jsonl"
OUT_DIR = ROOT / "results" / "01_data_preparation" / "01_benchmark_generation" / "02_qa_draft"
OUT = OUT_DIR / "qa_draft.jsonl"
OUT_CSV = OUT_DIR / "qa_draft_review.csv"
SUMMARY = OUT_DIR / "qa_draft_summary.json"


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def evidence_texts(row: dict) -> str:
    return " ".join(item.get("text", "") for item in row.get("evidence", []))


def write_review_csv(path: Path, rows: list[dict]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "question_id", "report_year", "question_type", "difficulty",
        "question", "answer", "evidence_page", "evidence_object_id",
        "evidence_text",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            first = row.get("evidence", [{}])[0] if row.get("evidence") else {}
            writer.writerow({
                "question_id": row.get("question_id", ""),
                "report_year": row.get("report_year", ""),
                "question_type": row.get("question_type", ""),
                "difficulty": row.get("difficulty", ""),
                "question": row.get("question", ""),
                "answer": row.get("answer", ""),
                "evidence_page": first.get("page", ""),
                "evidence_object_id": first.get("object_id", ""),
                "evidence_text": evidence_texts(row),
            })


def first_sentence(text: str, limit: int = 260) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^Equinor annual report \d{4}, page \d+, [^.]+\. ?", "", text)
    match = re.search(r"(.{40,}?[.!?])\s", text)
    sent = match.group(1) if match else text[:limit]
    return sent[:limit].strip()


def numeric_answer(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    number_re = re.compile(r"\(?\d[\d,]*(?:\.\d+)?%?\)?")
    unit_re = re.compile(
        r"\b(NOK|USD|million|billion|mboe|boe|barrels?|shares?|employees|countries|leases|licences)\b|%",
        re.I,
    )
    for sentence in sentences:
        if number_re.search(sentence) and unit_re.search(sentence) and len(sentence) >= 35:
            return sentence[:320].strip()
    for sentence in sentences:
        if number_re.search(sentence) and len(sentence) >= 45:
            return sentence[:320].strip()
    return first_sentence(text)


def metric_hint(text: str) -> str:
    text = re.sub(r"^Equinor annual report \d{4}, page \d+, [^.]+\. ?", "", text.strip())
    lower = text.lower()
    metrics = [
        "net income", "revenues", "total revenues and other income",
        "net operating income", "cash flows", "dividend", "roace",
        "proved reserves", "production", "income before tax",
        "earnings per share", "total comprehensive income",
    ]
    for metric in metrics:
        if metric in lower:
            return metric
    first = first_sentence(text, limit=140)
    first = re.sub(r"\(?\d[\d,]*(?:\.\d+)?%?\)?", "", first)
    first = re.sub(r"\s+", " ", first).strip(" .,:;")
    return first[:80] if first else "the reported item"


def topic_hint(text: str) -> str:
    metric = metric_hint(text)
    if metric != "the reported item":
        return metric
    sentence = first_sentence(text, limit=180)
    sentence = re.sub(r"\([^)]{0,50}\)", "", sentence)
    sentence = re.sub(r"\b\d[\d,]*(?:\.\d+)?%?\b", "", sentence)
    words = re.findall(r"[A-Za-z][A-Za-z&'-]+", sentence)
    stop = {
        "according", "statoil", "equinor", "annual", "report", "the", "and",
        "for", "with", "from", "that", "this", "were", "was", "are", "our",
        "their", "there", "into", "after", "before", "during",
    }
    picked = [word for word in words if word.lower() not in stop]
    return " ".join(picked[:6]).lower() or "the selected disclosure"


TOPIC_LABELS = {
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


def shared_topic(texts: list[str]) -> str:
    joined = " ".join(texts).lower()
    best = ("the selected topic", 0)
    for label, terms in TOPIC_LABELS.items():
        value = sum(1 for term in terms if term in joined)
        if value > best[1]:
            best = (label, value)
    return best[0]


def topic_sentence(text: str, topic: str) -> str:
    terms = TOPIC_LABELS.get(topic, ())
    sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip())
    for sentence in sentences:
        lower = sentence.lower()
        if len(sentence) >= 45 and any(term in lower for term in terms):
            return sentence[:220].strip()
    return first_sentence(text, limit=220)


def multi_hop_answer(evidence: list[dict], topic: str) -> str:
    first = topic_sentence(evidence[0].get("text", ""), topic)
    second = topic_sentence(evidence[1].get("text", ""), topic)
    page_one = evidence[0].get("page", "")
    page_two = evidence[1].get("page", "")
    return f"One disclosure on page {page_one} states that {first} Another disclosure on page {page_two} states that {second}"


def answer_type(kind: str) -> str:
    if kind in {"numerical_extraction", "table_grounded"}:
        return "number"
    if kind == "temporal_year_specific":
        return "comparison"
    if kind == "unanswerable_insufficient":
        return "insufficient"
    if kind in {"causal_explanatory", "multi_hop_cross_section", "definition_policy"}:
        return "explanation"
    return "span"


def modality(kind: str, evidence: list[dict]) -> str:
    if kind == "visual_chart_layout":
        return "figure"
    if kind == "unanswerable_insufficient":
        return "none"
    if len(evidence) > 1:
        return "mixed"
    if evidence and evidence[0].get("object_type") == "table":
        return "table"
    return "text"


def scope(kind: str, evidence: list[dict]) -> str:
    if kind == "unanswerable_insufficient":
        return "none"
    if kind == "visual_chart_layout":
        return "chart"
    if kind == "table_grounded":
        return "table_row"
    if len(evidence) > 1:
        return "cross_section"
    return "single_paragraph"


def make_question(kind: str, year: int, text: str, index: int, page: int | str, evidence: list[dict] | None = None) -> tuple[str, str, str]:
    metric = topic_hint(text)
    sentence = first_sentence(text)
    page_part = f" on page {page}" if page else ""

    if kind == "text_direct_factual":
        return f"According to the {year} annual report{page_part}, what information is given about {metric}?", sentence, "medium"
    if kind == "numerical_extraction":
        return f"According to the {year} annual report{page_part}, what numerical value is reported for {metric}?", numeric_answer(text), "easy"
    if kind == "definition_policy":
        return f"According to the {year} annual report{page_part}, how does Statoil describe or define {metric}?", sentence, "medium"
    if kind == "causal_explanatory":
        return f"According to the {year} annual report{page_part}, what factors explain {metric}?", sentence, "medium"
    if kind == "temporal_year_specific":
        return f"According to the {year} annual report{page_part}, how does {metric} compare across the years mentioned?", sentence, "hard"
    if kind == "table_grounded":
        return f"According to the table in the {year} annual report{page_part}, what value is reported for {metric}?", numeric_answer(text), "medium"
    if kind == "multi_hop_cross_section":
        evidence = evidence or []
        texts = [item.get("text", "") for item in evidence]
        topic = shared_topic(texts)
        pages = sorted({str(item.get("page", "")) for item in evidence if item.get("page", "")})
        page_text = " and ".join(pages[:2])
        answer = multi_hop_answer(evidence, topic) if len(evidence) >= 2 else sentence
        return f"According to the {year} annual report, what do the disclosures on pages {page_text} say about {topic}?", answer, "hard"
    if kind == "visual_chart_layout":
        return f"According to the visual evidence in the {year} annual report{page_part}, what does the figure, chart, or map show about {metric}?", sentence, "hard"
    unanswerable_templates = [
        "offshore wind market share percentage",
        "verified global offshore wind market share ranking",
        "daily electricity output from Hywind Tampen",
        "audited project-level solar power revenue",
        "board-approved hydrogen production volume",
        "quarterly battery storage utilization rate",
        "customer-level retail electricity churn rate",
        "exact carbon capture utilization revenue",
        "green bond investor allocation by institution",
        "monthly electric vehicle charging revenue",
        "offshore wind turbine availability percentage",
        "taxonomy-aligned revenue for individual wind farms",
        "power purchase agreement price for each renewable project",
        "verified methane leakage by individual supplier",
        "scope 3 emissions by named customer",
        "carbon credit purchase price by vendor",
        "annual data-center electricity consumption",
        "AI system operating cost for trading activities",
        "employee-level bonus payout by business area",
        "daily oil trading profit by desk",
        "precise refinery downtime by named maintenance contractor",
        "bank-by-bank cash deposit interest rate",
        "country-level payroll cost for every subsidiary",
        "supplier-level procurement emissions score",
        "hourly production profile for each offshore platform",
        "exact tax settlement amount by invoice number",
        "individual shareholder voting choice at the AGM",
        "customer names for all LNG cargoes",
        "daily realized Brent hedge price",
        "audited cybersecurity incident cost by system",
    ]
    global_index = max(0, (year - 2010) * 2 + (index - 41))
    topic = unanswerable_templates[global_index % len(unanswerable_templates)]
    return f"What exact {topic} does the {year} annual report disclose?", "Insufficient evidence.", "medium"


def constraints(year: int, text: str, kind: str) -> dict:
    unit = []
    if "%" in text:
        unit.append("%")
    if "nok" in text.lower():
        unit.append("NOK")
    if "usd" in text.lower():
        unit.append("USD")
    if "boe" in text.lower():
        unit.append("boe")
    return {
        "year": [str(year)],
        "company": ["Statoil" if year < 2018 else "Equinor"],
        "metric": [] if kind == "unanswerable_insufficient" else [topic_hint(text)],
        "entity": [],
        "unit": unit,
    }


def make_unique_question(question: str, seen: dict[str, int]) -> str:
    count = seen.get(question, 0)
    seen[question] = count + 1
    if count == 0:
        return question
    labels = ["second", "third", "fourth", "fifth"]
    label = labels[count - 1] if count - 1 < len(labels) else f"{count + 1}th"
    return question.rstrip("?") + f" in the {label} selected passage on that page?"


def main() -> None:
    if not IN.exists():
        raise FileNotFoundError(f"Run 01_select_evidence_for_qa.py first: {IN}")

    selections = read_jsonl(IN)
    by_year_count: dict[int, int] = {}
    seen_questions: dict[str, int] = {}
    rows = []

    for selection in selections:
        year = int(selection["report_year"])
        by_year_count[year] = by_year_count.get(year, 0) + 1
        qid = f"equinor_{year}_q{by_year_count[year]:03d}"
        kind = selection["target_question_type"]
        evidence = selection.get("evidence", [])
        text = " ".join(e.get("text", "") for e in evidence)
        page = evidence[0].get("page", "") if evidence else ""
        question, ans, difficulty = make_question(kind, year, text, by_year_count[year], page, evidence)
        question = make_unique_question(question, seen_questions)

        rows.append({
            "question_id": qid,
            "company": "Equinor",
            "report_year": year,
            "document_id": selection["document_id"],
            "question": question,
            "answer": ans,
            "is_answerable": kind != "unanswerable_insufficient",
            "question_type": kind,
            "difficulty": difficulty,
            "answer_type": answer_type(kind),
            "evidence_modality": modality(kind, evidence),
            "evidence_scope": scope(kind, evidence),
            "evidence": evidence,
            "constraints": constraints(year, text, kind),
            "hard_negatives": [],
            "validation": {
                "status": "draft",
                "validator": "",
                "checked_answer": False,
                "checked_evidence": False,
                "checked_year": False,
                "checked_unit": False,
            },
        })

    write_jsonl(OUT, rows)
    write_review_csv(OUT_CSV, rows)
    summary = {
        "rows": len(rows),
        "by_year": dict(sorted(__import__("collections").Counter(row["report_year"] for row in rows).items())),
        "by_type": dict(sorted(__import__("collections").Counter(row["question_type"] for row in rows).items())),
        "outputs": {"jsonl": str(OUT), "csv": str(OUT_CSV)},
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} QA drafts to {OUT}")
    print(f"Wrote review CSV to {OUT_CSV}")


if __name__ == "__main__":
    main()
