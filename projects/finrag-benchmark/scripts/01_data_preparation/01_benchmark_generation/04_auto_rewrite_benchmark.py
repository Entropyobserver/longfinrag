"""Rewrite QA drafts into a cleaner benchmark candidate."""
from __future__ import annotations
import csv, json, re
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
IN = ROOT / "results" / "01_data_preparation" / "01_benchmark_generation" / "03_hard_negatives" / "qa_with_hard_negatives.jsonl"
PDF_INVENTORY = ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "01_audit" / "pdf_inventory.csv"
OUT_DIR = ROOT / "results" / "01_data_preparation" / "01_benchmark_generation" / "04_auto_rewrite"
OUT_JSONL = OUT_DIR / "benchmark_auto_revised.jsonl"
OUT_CSV = OUT_DIR / "qa_review_auto_revised.csv"
SUMMARY = OUT_DIR / "auto_rewrite_summary.json"
STOPWORDS = {"the","and","for","with","from","that","this","were","was","are","our","their","there","into","after","before","during","according","annual","report","statoil","equinor","page","year","ended","december","compared","including","included","includes","selected","disclosure","information","statement","states"}
KNOWN_SUBJECTS = ["marketing, processing and renewable energy","total revenues and other income","net operating income","income before tax","earnings per share","total comprehensive income","net income","cash flows","operating expenses","proved reserves","production","revenues","dividend","share price","market value","roace","tax","impairment","liquidity","financial risk","emissions","governance"]
TOPIC_LABELS = {"production and reserves":("production","volumes","mboe","boe","reserves","field"),"revenues and income":("revenue","revenues","income","earnings","profit","loss"),"cash flow and liquidity":("cash flow","cash flows","liquidity","working capital"),"tax and financial reporting":("tax","taxation","income tax","deferred tax"),"impairment and asset valuation":("impairment","write-down","recoverable","carrying amount"),"debt and financial risk":("debt","borrowings","interest rate","financial risk","liquidity risk"),"shares and dividends":("shares","shareholders","dividend","share price","earnings per share"),"climate and emissions":("emissions","co2","climate","carbon","greenhouse"),"governance":("board","committee","corporate assembly","governance","agm")}
ANSWER_WORD_LIMITS = {"text_direct_factual":80,"numerical_extraction":60,"definition_policy":90,"causal_explanatory":100,"temporal_year_specific":100,"table_grounded":80,"multi_hop_cross_section":140,"visual_chart_layout":100,"unanswerable_insufficient":3}
DEFINITION_CUES = ("defined as", "refers to", "means", "describes", "is defined", "are defined")
CAUSAL_CUES = ("due to", "because", "driven by", "mainly related to", "resulted from", "caused by", "partly offset")
UNIT_CUES = ("nok", "usd", "%", "million", "billion", "boe", "mboe", "shares", "employees", "countries")
def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle: return [json.loads(line) for line in handle if line.strip()]
def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows: handle.write(json.dumps(row, ensure_ascii=False) + "\n")
def read_page_counts() -> dict[int, int]:
    if not PDF_INVENTORY.exists(): return {}
    with PDF_INVENTORY.open("r", encoding="utf-8-sig", newline="") as handle: return {int(row["report_year"]): int(row["page_count"]) for row in csv.DictReader(handle)}
def norm(text: str) -> str: return re.sub(r"\s+", " ", text or "").strip()
def word_count(text: str) -> int: return len(re.findall(r"\b[\w'-]+\b", text or ""))
def evidence_texts(row: dict) -> list[str]: return [norm(item.get("text", "")) for item in row.get("evidence", []) if norm(item.get("text", ""))]
def split_sentences(text: str) -> list[str]: return [part.strip() for part in re.split(r"(?<=[.!?])\s+", norm(text)) if part.strip()]
def first_good_sentence(text: str, need_number: bool = False, limit: int = 260) -> str:
    for sentence in split_sentences(text):
        if len(re.findall(r"\b\d+\.\d+(?:\.\d+)*\b", sentence)) >= 6:
            continue
        if len(sentence) >= 35 and (not need_number or re.search(r"\d", sentence)): return sentence[:limit].strip()
    return norm(text)[:limit].strip()
def subject_from_text(text: str) -> str:
    lower = norm(text).lower()
    for subject in KNOWN_SUBJECTS:
        if subject in lower: return subject
    clean = re.sub(r"\([^)]{0,80}\)", " ", norm(text)); clean = re.sub(r"\b\d[\d,]*(?:\.\d+)?%?\b", " ", clean); clean = re.sub(r"[^A-Za-z&/' -]", " ", clean)
    words = [word for word in clean.split() if word.lower() not in STOPWORDS and len(word) > 2]
    if len(words) >= 2 and words[0].lower() == words[1].lower():
        return "the reported item"
    if len(set(word.lower() for word in words[:4])) <= 2 and len(words[:4]) >= 3:
        return "the reported item"
    return " ".join(words[:4]).lower() or "the selected item"
def question_terms(row: dict) -> set[str]:
    q = row.get("question", "")
    return {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'-]+", q) if w.lower() not in STOPWORDS and len(w) > 2}
def sentence_score(sentence: str, row: dict) -> int:
    lower = sentence.lower(); kind = row.get("question_type"); terms = question_terms(row)
    words = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'-]+", sentence)}
    score = len(terms & words) * 5
    score += min(len(re.findall(r"\d", sentence)), 8)
    if any(unit in lower for unit in UNIT_CUES): score += 8
    if kind == "definition_policy" and any(cue in lower for cue in DEFINITION_CUES): score += 12
    if kind == "causal_explanatory" and any(cue in lower for cue in CAUSAL_CUES): score += 12
    if kind == "temporal_year_specific": score += min(len(set(re.findall(r"\b20[0-2]\d\b", sentence))), 3) * 6
    if kind == "visual_chart_layout" and any(cue in lower for cue in ("figure", "chart", "map", "shows", "illustrates")): score += 8
    if len(sentence) < 25: score -= 8
    if len(sentence) > 420: score -= 5
    return score
def trim_to_words(text: str, limit: int) -> str:
    words = re.findall(r"\S+", norm(text))
    if len(words) <= limit: return norm(text)
    trimmed = " ".join(words[:limit]).rstrip(" ,;:")
    return trimmed + "."
def best_sentence(text: str, row: dict, need_number: bool = False) -> str:
    candidates = []
    for sentence in split_sentences(text):
        if len(re.findall(r"\b\d+\.\d+(?:\.\d+)*\b", sentence)) >= 6:
            continue
        if need_number and not re.search(r"\d", sentence):
            continue
        candidates.append(sentence)
    if not candidates:
        candidates = split_sentences(text) or [norm(text)]
    return sorted(candidates, key=lambda s: sentence_score(s, row), reverse=True)[0]
def compress_answer(row: dict, answer: str) -> str:
    kind = row.get("question_type")
    limit = ANSWER_WORD_LIMITS.get(kind, 100)
    if kind == "unanswerable_insufficient":
        return "Insufficient evidence."
    if word_count(answer) <= limit:
        return norm(answer)
    texts = evidence_texts(row)
    if kind == "multi_hop_cross_section" and len(texts) >= 2:
        first = trim_to_words(best_sentence(texts[0], row), limit // 2)
        second = trim_to_words(best_sentence(texts[1], row), limit // 2)
        return trim_to_words(f"One disclosure states that {first} Another disclosure states that {second}", limit)
    joined = " ".join(texts)
    need_number = kind in {"numerical_extraction", "table_grounded", "temporal_year_specific"}
    return trim_to_words(best_sentence(joined, row, need_number=need_number), limit)
def shared_topic(texts: list[str]) -> str:
    joined = " ".join(texts).lower(); best = ("the selected topic", 0)
    for label, terms in TOPIC_LABELS.items():
        score = sum(1 for term in terms if term in joined)
        if score > best[1]: best = (label, score)
    return best[0]
def topic_sentence(text: str, topic: str, limit: int = 220) -> str:
    terms = TOPIC_LABELS.get(topic, ())
    for sentence in split_sentences(text):
        lower = sentence.lower()
        if len(sentence) >= 45 and any(term in lower for term in terms): return sentence[:limit].strip()
    return first_good_sentence(text, limit=limit)
def compact_table_fact(text: str) -> str:
    row = re.search(r"([A-Z][A-Za-z][A-Za-z ,&/'()-]{5,90})\s+(-?\(?\d[\d,]*(?:\.\d+)?\)?%?)(?:\s+(-?\(?\d[\d,]*(?:\.\d+)?\)?%?))?", norm(text))
    if not row: return ""
    label = row.group(1).strip(); values = [value.strip(".,") for value in row.groups()[1:] if value]
    return f"{label}: {', '.join(values)}." if values else ""
def clean_answer(row: dict) -> str:
    kind = row.get("question_type"); texts = evidence_texts(row); joined = " ".join(texts)
    if kind == "unanswerable_insufficient": return "Insufficient evidence."
    if kind == "multi_hop_cross_section" and len(texts) >= 2:
        topic = shared_topic(texts); return f"One disclosure states that {topic_sentence(texts[0], topic)} Another disclosure states that {topic_sentence(texts[1], topic)}"
    if kind == "table_grounded": return first_good_sentence(joined, need_number=True)
    if kind in {"numerical_extraction", "temporal_year_specific"}: return first_good_sentence(joined, need_number=True)
    return first_good_sentence(joined)
def clean_question(row: dict, answer: str) -> str:
    year = row["report_year"]; kind = row.get("question_type")
    if kind == "unanswerable_insufficient": return row.get("question", "").replace(" annual report", " report")
    if kind == "multi_hop_cross_section": return f"What does the {year} report say about {shared_topic(evidence_texts(row))} across the selected disclosures?"
    subject = subject_from_text(answer)
    templates = {"text_direct_factual":f"What does the {year} report say about {subject}?","numerical_extraction":f"What numerical information is reported for {subject} in {year}?","definition_policy":f"How does the {year} report describe {subject}?","causal_explanatory":f"What explanation is given for {subject} in {year}?","temporal_year_specific":f"How does {subject} compare across the years reported in {year}?","table_grounded":f"What values are reported for {subject} in the {year} table?","visual_chart_layout":f"What does the {year} figure, chart, or map show about {subject}?"}
    return templates.get(kind, f"What does the {year} report say about {subject}?")
def make_unique(question: str, seen: Counter[str]) -> str:
    seen[question] += 1
    if seen[question] == 1:
        return question
    labels = {2: "in a separate disclosure", 3: "in another related disclosure", 4: "in a later selected disclosure"}
    suffix = labels.get(seen[question], f"in selected disclosure {seen[question]}")
    return question.rstrip("?") + f" {suffix}?"
def revise_rows(rows: list[dict]) -> list[dict]:
    page_counts = read_page_counts(); seen: Counter[str] = Counter(); revised = []
    for row in rows:
        answer = compress_answer(row, clean_answer(row)); evidence = row.get("evidence", []); source_page_count = page_counts.get(int(row["report_year"])); evidence_page = evidence[0].get("page") if evidence else None; position = round(float(evidence_page) / float(source_page_count), 4) if source_page_count and evidence_page else None
        updated = dict(row); updated.update({"question": make_unique(clean_question(row, answer), seen), "answer": answer, "dataset_version": "LongFinRAG-v2-auto-revised", "source": "evidence_first_rule_auto_revised", "metadata": {**row.get("metadata", {}), "source_page_count": source_page_count, "evidence_page_position": position}, "validation": {"status": "auto_revised_pending_final_clean", "validator": "", "checked_answer": False, "checked_evidence": False, "checked_year": False, "checked_unit": False}, "revision": {"original_question": row.get("question", ""), "original_answer": row.get("answer", ""), "rewrite_reason": "Remove page-based template wording and align answer with evidence."}})
        if updated.get("question_type") != "unanswerable_insufficient": updated["constraints"] = {**updated.get("constraints", {}), "metric": [subject_from_text(answer)]}
        revised.append(updated)
    return revised
def write_csv(path: Path, rows: list[dict]) -> None:
    fields = ["question_id", "report_year", "question_type", "difficulty", "question", "answer", "evidence_page", "source_page_count", "evidence_page_position", "evidence_object_id", "evidence_text"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for row in rows:
            evidence = row.get("evidence", []); first = evidence[0] if evidence else {}; metadata = row.get("metadata", {})
            writer.writerow({"question_id": row.get("question_id", ""), "report_year": row.get("report_year", ""), "question_type": row.get("question_type", ""), "difficulty": row.get("difficulty", ""), "question": row.get("question", ""), "answer": row.get("answer", ""), "evidence_page": first.get("page", ""), "source_page_count": metadata.get("source_page_count", ""), "evidence_page_position": metadata.get("evidence_page_position", ""), "evidence_object_id": first.get("object_id", ""), "evidence_text": " ".join(evidence_texts(row))})
def main() -> None:
    if not IN.exists(): raise FileNotFoundError(f"Run 03_add_hard_negatives.py first: {IN}")
    rows = revise_rows(read_jsonl(IN)); write_jsonl(OUT_JSONL, rows); write_csv(OUT_CSV, rows)
    summary = {"input_rows": len(rows), "output_rows": len(rows), "by_type": dict(sorted(Counter(row["question_type"] for row in rows).items())), "by_year": dict(sorted(Counter(row["report_year"] for row in rows).items())), "duplicate_questions": len(rows) - len({row["question"] for row in rows}), "outputs": {"jsonl": str(OUT_JSONL), "csv": str(OUT_CSV), "summary": str(SUMMARY)}}
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"); print(json.dumps(summary, ensure_ascii=False, indent=2))
if __name__ == "__main__": main()
