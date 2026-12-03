#!/usr/bin/env python3
"""Run failure-aware adaptive retrieval without using gold evidence for routing.

The prototype starts from an unrestricted BM25+BGE-M3 RRF result. Observable
signals from the ranked list predict report, page, object, and missing-hop risk.
Only questions with a predicted risk are re-retrieved through a report-page-
object cascade. Gold evidence is copied to the output for later evaluation but
is never read by the detector or recovery policy.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from rank_bm25 import BM25Okapi


DEFAULT_QUESTIONS = Path("results/02_eval_corpus/eval_questions.jsonl")
DEFAULT_CORPUS = Path("results/02_eval_corpus/eval_corpus.jsonl")
DEFAULT_BM25 = Path("results/04_bm25/bm25_topk.jsonl")
DEFAULT_DENSE = Path("results/05_dense/BAAI__bge-m3_topk.jsonl")
DEFAULT_OUTPUT = Path("results/17_failure_aware_rag/adaptive_retrieval_topk.jsonl")
DEFAULT_SUMMARY = Path("results/17_failure_aware_rag/adaptive_retrieval_run_summary.json")

TOP_K = 10
RRF_K = 60
REPORT_CONCENTRATION_THRESHOLD = 0.28
PAGE_CONCENTRATION_THRESHOLD = 0.22
OBJECT_COVERAGE_THRESHOLD = 0.42
HOP_COVERAGE_THRESHOLD = 0.40
ABSTAIN_COVERAGE_THRESHOLD = 0.20

STOPWORDS = {
    "a", "about", "according", "after", "an", "and", "annual", "are", "as",
    "at", "be", "been", "before", "between", "by", "did", "do", "does",
    "during", "for", "from", "had", "has", "have", "how", "in", "into",
    "is", "it", "its", "much", "of", "on", "or", "report", "reported",
    "statoil", "equinor", "than", "that", "the", "their", "these", "this",
    "to", "under", "was", "were", "what", "when", "which", "who", "why",
    "with", "year"
}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:[.,][0-9]+)?", text.lower())
    return [token for token in tokens if len(token) > 1 and token not in STOPWORDS]


def lexical_coverage(query: str, text: str) -> float:
    query_tokens = set(tokenize(query))
    if not query_tokens:
        return 0.0
    text_tokens = set(tokenize(text))
    return len(query_tokens & text_tokens) / len(query_tokens)


def split_requirements(question: str) -> list[str]:
    """Infer multi-part information needs from the question text alone."""
    normalized = re.sub(r"\s+", " ", question.strip())
    patterns = [
        r",\s+and\s+(?=what|why|how|which|who|where|when)",
        r",\s+and\s+",
        r"\s+and\s+(?=what|why|how|which|who|where|when)",
        r";\s*(?=what|why|how|which|who|where|when)",
        r"\?\s*(?=what|why|how|which|who|where|when)",
    ]
    parts = [normalized]
    for pattern in patterns:
        expanded = []
        for part in parts:
            expanded.extend(re.split(pattern, part, flags=re.IGNORECASE))
        parts = expanded
    parts = [part.strip(" ,;?") for part in parts if len(tokenize(part)) >= 3]
    return parts if len(parts) > 1 else [normalized]


def explicit_report_years(question: str) -> list[int]:
    return sorted({int(year) for year in re.findall(r"\b(?:19|20)\d{2}\b", question) if 2010 <= int(year) <= 2024})


def result_map(path: Path) -> dict[str, dict]:
    return {row["question_id"]: row for row in load_jsonl(path)}


def normalize_item(item: dict, source: str) -> dict:
    text = item.get("text") or item.get("text_preview") or ""
    return {
        "object_id": item["object_id"],
        "document_id": item.get("document_id"),
        "report_year": item.get("report_year"),
        "page": item.get("page"),
        "object_type": item.get("object_type"),
        "page_type": item.get("page_type"),
        "text": text,
        "source": source,
    }


def fuse_initial(bm25_row: dict, dense_row: dict) -> tuple[list[dict], dict]:
    scores: dict[str, float] = defaultdict(float)
    items: dict[str, dict] = {}
    ranks_by_source: dict[str, dict[str, int]] = defaultdict(dict)
    for source, row in (("bm25", bm25_row), ("bge_m3", dense_row)):
        for rank, raw in enumerate(row.get("top_k", [])[:TOP_K], start=1):
            item = normalize_item(raw, source)
            object_id = item["object_id"]
            scores[object_id] += 1.0 / (RRF_K + rank)
            items.setdefault(object_id, item)
            ranks_by_source[object_id][source] = rank
    ranked_ids = sorted(scores, key=lambda object_id: (-scores[object_id], object_id))
    top_items = []
    for rank, object_id in enumerate(ranked_ids[:TOP_K], start=1):
        item = dict(items[object_id])
        item.update({
            "rank": rank,
            "score": scores[object_id],
            "source_ranks": ranks_by_source[object_id],
        })
        top_items.append(item)
    bm25_doc = bm25_row.get("top_k", [{}])[0].get("document_id") if bm25_row.get("top_k") else None
    dense_doc = dense_row.get("top_k", [{}])[0].get("document_id") if dense_row.get("top_k") else None
    return top_items, {"top_report_agreement": bm25_doc == dense_doc, "bm25_top_report": bm25_doc, "dense_top_report": dense_doc}


def concentration(items: list[dict], field: str) -> tuple[object | None, float, dict]:
    weighted: dict[object, float] = defaultdict(float)
    for item in items:
        key = item.get(field)
        if key is not None:
            weighted[key] += 1.0 / (RRF_K + int(item.get("rank", TOP_K)))
    total = sum(weighted.values())
    if not weighted or total == 0:
        return None, 0.0, {}
    best = max(weighted, key=weighted.get)
    shares = {str(key): value / total for key, value in weighted.items()}
    return best, weighted[best] / total, shares


def detect_risks(question: str, initial: list[dict], agreement: dict) -> dict:
    requirements = split_requirements(question)
    top_report, report_concentration, report_shares = concentration(initial, "document_id")
    top_page, page_concentration, page_shares = concentration(
        [item for item in initial if item.get("document_id") == top_report], "page"
    )
    object_coverage = max((lexical_coverage(question, item.get("text", "")) for item in initial[:5]), default=0.0)
    requirement_coverages = [
        max((lexical_coverage(requirement, item.get("text", "")) for item in initial[:5]), default=0.0)
        for requirement in requirements
    ]
    explicit_years = explicit_report_years(question)
    top_report_year = next(
        (item.get("report_year") for item in initial if item.get("document_id") == top_report), None
    )
    explicit_year_mismatch = len(explicit_years) == 1 and top_report_year != explicit_years[0]
    report_risk = explicit_year_mismatch or (
        not explicit_years
        and not agreement["top_report_agreement"]
        and report_concentration < REPORT_CONCENTRATION_THRESHOLD
    )
    missing_hop_risk = len(requirements) > 1 and min(requirement_coverages) < HOP_COVERAGE_THRESHOLD
    page_risk = (
        not report_risk
        and page_concentration < PAGE_CONCENTRATION_THRESHOLD
        and object_coverage < 0.55
    )
    object_risk = not report_risk and not page_risk and object_coverage < OBJECT_COVERAGE_THRESHOLD
    risks = []
    if report_risk:
        risks.append("wrong_report_risk")
    if page_risk:
        risks.append("wrong_page_risk")
    if object_risk:
        risks.append("wrong_object_risk")
    if missing_hop_risk:
        risks.append("missing_hop_risk")
    return {
        "predicted_risks": risks,
        "requirements": requirements,
        "requirement_coverages_initial": requirement_coverages,
        "top_report": top_report,
        "top_page": top_page,
        "report_concentration": report_concentration,
        "page_concentration": page_concentration,
        "object_coverage": object_coverage,
        "explicit_report_years": explicit_years,
        "explicit_year_mismatch": explicit_year_mismatch,
        "report_shares": report_shares,
        "page_shares": page_shares,
        **agreement,
    }


def build_corpus_indexes(corpus: list[dict]) -> tuple[dict, dict, dict]:
    objects_by_page: dict[tuple[str, int], list[dict]] = defaultdict(list)
    pages_by_report: dict[str, dict[int, str]] = defaultdict(dict)
    reports: dict[str, list[dict]] = defaultdict(list)
    page_parts: dict[tuple[str, int], list[str]] = defaultdict(list)
    for item in corpus:
        document_id = item["document_id"]
        page = int(item["page"])
        objects_by_page[(document_id, page)].append(item)
        page_parts[(document_id, page)].append(item.get("text", ""))
        reports[document_id].append(item)
    for (document_id, page), texts in page_parts.items():
        pages_by_report[document_id][page] = " ".join(texts)
    return objects_by_page, pages_by_report, reports


def build_global_bm25(corpus: list[dict]) -> BM25Okapi:
    return BM25Okapi([tokenize(item.get("text", "")) for item in corpus])


def global_bm25_result(question: dict, corpus: list[dict], index: BM25Okapi) -> dict:
    scores = index.get_scores(tokenize(question["question"]))
    order = sorted(range(len(corpus)), key=lambda idx: (-float(scores[idx]), corpus[idx]["object_id"]))[:TOP_K]
    top_k = []
    for rank, idx in enumerate(order, start=1):
        item = corpus[idx]
        top_k.append({
            "rank": rank,
            "object_id": item["object_id"],
            "score": float(scores[idx]),
            "document_id": item.get("document_id"),
            "report_year": item.get("report_year"),
            "page": item.get("page"),
            "object_type": item.get("object_type"),
            "page_type": item.get("page_type"),
            "text": item.get("text", ""),
        })
    return {"question_id": question["question_id"], "top_k": top_k}


def candidate_reports(initial: list[dict], limit: int) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for item in initial:
        if item.get("document_id"):
            scores[item["document_id"]] += 1.0 / (RRF_K + int(item["rank"]))
    return sorted(scores, key=lambda key: (-scores[key], key))[:limit]


def reports_for_years(pages_by_report: dict, years: list[int]) -> list[str]:
    selected = []
    for document_id in pages_by_report:
        match = re.search(r"_(\d{4})_annual_report$", document_id)
        if match and int(match.group(1)) in years:
            selected.append(document_id)
    return sorted(selected)


def bm25_rank(query: str, rows: list[tuple[object, str]]) -> list[tuple[object, float]]:
    if not rows:
        return []
    tokenized = [tokenize(text) for _, text in rows]
    index = BM25Okapi(tokenized)
    scores = index.get_scores(tokenize(query))
    order = sorted(range(len(rows)), key=lambda idx: (-float(scores[idx]), str(rows[idx][0])))
    return [(rows[idx][0], float(scores[idx])) for idx in order]


def retrieve_pages(query: str, report_ids: list[str], pages_by_report: dict, limit: int, add_adjacent: bool) -> list[dict]:
    rows = []
    for document_id in report_ids:
        for page, text in pages_by_report.get(document_id, {}).items():
            rows.append(((document_id, page), text))
    ranked = bm25_rank(query, rows)[:limit]
    pages = []
    seen = set()
    for rank, ((document_id, page), score) in enumerate(ranked, start=1):
        if (document_id, page) not in seen:
            pages.append({"document_id": document_id, "page": page, "page_rank": rank, "page_score": score})
            seen.add((document_id, page))
        if add_adjacent:
            for neighbor in (page - 1, page + 1):
                if neighbor in pages_by_report.get(document_id, {}) and (document_id, neighbor) not in seen:
                    pages.append({"document_id": document_id, "page": neighbor, "page_rank": rank + 0.5, "page_score": score * 0.95})
                    seen.add((document_id, neighbor))
    return pages


def retrieve_objects(query: str, pages: list[dict], objects_by_page: dict, initial: list[dict], limit: int = TOP_K) -> list[dict]:
    candidates: dict[str, dict] = {}
    page_rank: dict[str, float] = {}
    for page in pages:
        key = (page["document_id"], int(page["page"]))
        for item in objects_by_page.get(key, []):
            candidates[item["object_id"]] = item
            page_rank[item["object_id"]] = min(page["page_rank"], page_rank.get(item["object_id"], math.inf))
    if not candidates:
        return []
    candidate_list = list(candidates.values())
    ranked = bm25_rank(query, [(item["object_id"], item.get("text", "")) for item in candidate_list])
    object_rank = {object_id: rank for rank, (object_id, _) in enumerate(ranked, start=1)}
    bm25_score = dict(ranked)
    initial_rank = {item["object_id"]: item["rank"] for item in initial}
    scores = {}
    for object_id in candidates:
        score = 1.0 / (RRF_K + page_rank[object_id]) + 1.0 / (RRF_K + object_rank[object_id])
        if object_id in initial_rank:
            score += 1.0 / (RRF_K + initial_rank[object_id])
        scores[object_id] = score
    ordered = sorted(candidates, key=lambda object_id: (-scores[object_id], object_id))[:limit]
    output = []
    for rank, object_id in enumerate(ordered, start=1):
        item = candidates[object_id]
        output.append({
            "rank": rank,
            "object_id": object_id,
            "document_id": item.get("document_id"),
            "report_year": item.get("report_year"),
            "page": item.get("page"),
            "object_type": item.get("object_type"),
            "page_type": item.get("page_type"),
            "text": item.get("text", ""),
            "score": scores[object_id],
            "page_rank": page_rank[object_id],
            "object_bm25_rank": object_rank[object_id],
            "object_bm25_score": bm25_score[object_id],
        })
    return output


def merge_requirement_results(requirement_results: list[list[dict]], limit: int = TOP_K) -> list[dict]:
    scores: dict[str, float] = defaultdict(float)
    items: dict[str, dict] = {}
    requirement_hits: dict[str, list[int]] = defaultdict(list)
    for requirement_idx, result in enumerate(requirement_results):
        for rank, item in enumerate(result, start=1):
            object_id = item["object_id"]
            scores[object_id] += 1.0 / (RRF_K + rank)
            items.setdefault(object_id, item)
            requirement_hits[object_id].append(requirement_idx)
    ordered = sorted(scores, key=lambda object_id: (-scores[object_id], object_id))[:limit]
    output = []
    for rank, object_id in enumerate(ordered, start=1):
        item = dict(items[object_id])
        item.update({"rank": rank, "score": scores[object_id], "requirement_indices": requirement_hits[object_id]})
        output.append(item)
    return output


def apply_recovery(question: str, initial: list[dict], detection: dict, objects_by_page: dict, pages_by_report: dict) -> tuple[list[dict], list[str]]:
    risks = set(detection["predicted_risks"])
    if not risks:
        return initial, ["accept_initial"]
    actions = []
    report_limit = 3 if "wrong_report_risk" in risks else 1
    explicit_reports = reports_for_years(pages_by_report, detection.get("explicit_report_years", []))
    if detection.get("explicit_year_mismatch") and explicit_reports:
        report_ids = explicit_reports
        actions.append("route_to_explicit_query_year")
    else:
        report_ids = candidate_reports(initial, report_limit)
        actions.append("expand_top3_reports" if report_limit == 3 else "retain_top_report")
    page_limit = 10 if "wrong_page_risk" in risks or "wrong_report_risk" in risks else 5
    add_adjacent = "wrong_page_risk" in risks
    if page_limit == 10:
        actions.append("retrieve_top10_pages")
    if add_adjacent:
        actions.append("add_adjacent_pages")
    pages = retrieve_pages(question, report_ids, pages_by_report, page_limit, add_adjacent)
    recovered = retrieve_objects(question, pages, objects_by_page, initial, TOP_K)
    if "wrong_object_risk" in risks:
        actions.append("page_conditioned_object_rerank")
    if "missing_hop_risk" in risks:
        actions.append("requirement_decomposition")
        requirement_results = []
        for requirement in detection["requirements"]:
            req_pages = retrieve_pages(requirement, report_ids, pages_by_report, 10, True)
            requirement_results.append(retrieve_objects(requirement, req_pages, objects_by_page, initial, TOP_K))
        recovered = merge_requirement_results(requirement_results, TOP_K)
        actions.append("complementary_requirement_retrieval")
    if not recovered:
        actions.append("retain_initial_no_recovery_candidates")
        return initial, actions

    requirements = detection["requirements"]
    initial_coverages = [
        max((lexical_coverage(requirement, item.get("text", "")) for item in initial[:5]), default=0.0)
        for requirement in requirements
    ]
    recovered_coverages = [
        max((lexical_coverage(requirement, item.get("text", "")) for item in recovered[:5]), default=0.0)
        for requirement in requirements
    ]
    initial_min = min(initial_coverages) if initial_coverages else 0.0
    recovered_min = min(recovered_coverages) if recovered_coverages else 0.0
    explicit_correction = detection.get("explicit_year_mismatch", False)
    if not explicit_correction and recovered_min < initial_min + 0.05:
        actions.append("retain_initial_no_confidence_gain")
        return initial, actions
    actions.append("accept_recovered_evidence")
    return recovered, actions


def verify_and_abstain(question: str, requirements: list[str], results: list[dict]) -> tuple[bool, list[float]]:
    coverages = [
        max((lexical_coverage(requirement, item.get("text", "")) for item in results[:5]), default=0.0)
        for requirement in requirements
    ]
    abstain = not coverages or min(coverages) < ABSTAIN_COVERAGE_THRESHOLD
    return abstain, coverages


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--bm25", type=Path, default=DEFAULT_BM25)
    parser.add_argument("--dense", type=Path, default=DEFAULT_DENSE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()

    questions = load_jsonl(args.questions)
    corpus = load_jsonl(args.corpus)
    bm25 = result_map(args.bm25)
    dense = result_map(args.dense)
    objects_by_page, pages_by_report, _ = build_corpus_indexes(corpus)
    global_index = None

    outputs = []
    risk_counts = Counter()
    action_counts = Counter()
    abstained = 0
    for question in questions:
        question_id = question["question_id"]
        if question_id in bm25 and question_id in dense:
            initial, agreement = fuse_initial(bm25[question_id], dense[question_id])
            initial_method = "unrestricted_rrf_bm25_bge_m3"
        else:
            if global_index is None:
                global_index = build_global_bm25(corpus)
            fallback = global_bm25_result(question, corpus, global_index)
            initial, agreement = fuse_initial(fallback, fallback)
            initial_method = "unrestricted_bm25_fallback"
        detection = detect_risks(question["question"], initial, agreement)
        final, actions = apply_recovery(
            question["question"], initial, detection, objects_by_page, pages_by_report
        )
        abstain, final_coverages = verify_and_abstain(
            question["question"], detection["requirements"], final
        )
        risk_counts.update(detection["predicted_risks"] or ["no_predicted_risk"])
        action_counts.update(actions)
        abstained += int(abstain)
        outputs.append({
            "question_id": question_id,
            "question": question["question"],
            "question_type": question.get("question_type"),
            "is_answerable": bool(question.get("is_answerable")),
            "document_id": question.get("document_id"),
            "report_year": question.get("report_year"),
            "gold_evidence_object_ids": question.get("gold_evidence_object_ids", []),
            "gold_evidence_pages": question.get("gold_evidence_pages", []),
            "initial_method": initial_method,
            "initial_top_k": initial,
            "detection": detection,
            "recovery_actions": actions,
            "abstained": abstain,
            "final_requirement_coverages": final_coverages,
            "top_k": final,
        })

    write_jsonl(args.output, outputs)
    summary = {
        "questions": len(outputs),
        "corpus_units": len(corpus),
        "decision_inputs": "retrieval ranks, metadata, lexical coverage, and query decomposition only",
        "gold_used_for_routing": False,
        "risk_counts": dict(sorted(risk_counts.items())),
        "action_counts": dict(sorted(action_counts.items())),
        "abstained": abstained,
        "output": str(args.output),
        "fixed_thresholds": {
            "report_concentration": REPORT_CONCENTRATION_THRESHOLD,
            "page_concentration": PAGE_CONCENTRATION_THRESHOLD,
            "object_coverage": OBJECT_COVERAGE_THRESHOLD,
            "hop_coverage": HOP_COVERAGE_THRESHOLD,
            "abstain_coverage": ABSTAIN_COVERAGE_THRESHOLD,
        },
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
