#!/usr/bin/env python3
"""Build a stratified end-to-end RAG evaluation input set.

Outputs:
  data/02_end_to_end/e2e_sample_90.jsonl
  results/16_end_to_end/qa/inputs/e2e_inputs.jsonl
  results/16_end_to_end/qa/inputs/e2e_input_summary.json
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = (
    PROJECT_ROOT
    / "results"
    / "01_data_preparation"
    / "01_benchmark_generation"
    / "10_qa_audit_replacement"
    / "benchmark_candidate_720.jsonl"
)
BM25_YEAR = PROJECT_ROOT / "results" / "04_bm25" / "bm25_year_topk.jsonl"
BEST_RAG = (
    PROJECT_ROOT
    / "results"
    / "07_reranker"
    / "hybrid_rrf_bm25_year__intfloat__e5-large-v2_year__rerank_topk.jsonl"
)
SAMPLE_DIR = PROJECT_ROOT.parents[1] / "data" / "02_end_to_end"
OUTPUT_DIR = PROJECT_ROOT / "results" / "16_end_to_end" / "qa" / "inputs"


SETTINGS = {
    "closed_book": None,
    "bm25_year_rag": BM25_YEAR,
    "hybrid_rerank_rag": BEST_RAG,
    "oracle_evidence": None,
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


def evidence_texts_from_benchmark(item: dict, top_k: int) -> list[dict]:
    evidence = []
    for rank, ev in enumerate(item.get("evidence", [])[:top_k], start=1):
        evidence.append(
            {
                "rank": rank,
                "source": "oracle",
                "object_id": ev.get("object_id") or ev.get("unit_id"),
                "document_id": item.get("document_id"),
                "page": ev.get("page"),
                "object_type": ev.get("object_type"),
                "text": ev.get("text", ""),
            }
        )
    return evidence


def evidence_texts_from_retrieval(question_id: str, retrieval_by_qid: dict[str, dict], top_k: int) -> list[dict]:
    row = retrieval_by_qid.get(question_id, {})
    evidence = []
    for item in row.get("top_k", [])[:top_k]:
        evidence.append(
            {
                "rank": item.get("rank"),
                "source": row.get("method"),
                "object_id": item.get("object_id"),
                "document_id": item.get("document_id"),
                "page": item.get("page"),
                "object_type": item.get("object_type"),
                "text": item.get("text") or item.get("text_preview", ""),
            }
        )
    return evidence


def format_evidence(evidence: list[dict], max_chars: int) -> str:
    if not evidence:
        return "No evidence provided."
    blocks = []
    remaining = max_chars
    for ev in evidence:
        text = " ".join((ev.get("text") or "").split())
        prefix = f"[{ev.get('rank')}] {ev.get('document_id')}, page {ev.get('page')}, {ev.get('object_type')}: "
        allowed = max(0, remaining - len(prefix))
        if allowed <= 0:
            break
        clipped = text[:allowed]
        blocks.append(prefix + clipped)
        remaining -= len(prefix) + len(clipped)
    return "\n\n".join(blocks) if blocks else "No evidence provided."


PROMPT_VERSION = "e2e_qa_v2"


def build_prompt(setting: str, question: str, evidence: list[dict], max_evidence_chars: int) -> tuple[str, str]:
    if setting == "closed_book":
        system_prompt = "You are a careful financial question-answering system."
        prompt = (
            "Answer the question from your internal knowledge without retrieved evidence.\n"
            "If you cannot answer reliably, answer exactly: Insufficient evidence.\n"
            "Return only a concise final answer.\n\n"
            f"Question:\n{question}\n\n"
            "Answer:"
        )
        return system_prompt, prompt

    evidence_block = format_evidence(evidence, max_evidence_chars)
    system_prompt = "You are a careful financial-document QA system. Use only the supplied evidence."
    prompt = (
        "Answer the question using only the provided evidence.\n"
        "If the evidence is insufficient, answer exactly: Insufficient evidence.\n"
        "Return only a concise final answer.\n"
        "When answering, cite the supporting evidence using square brackets, for example [1].\n\n"
        "Cite only evidence that directly supports the answer; do not cite merely related evidence.\n\n"
        f"Question:\n{question}\n\n"
        f"Evidence:\n{evidence_block}\n\n"
        "Answer:"
    )
    return system_prompt, prompt


def select_sample(rows: list[dict], per_type: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[row["question_type"]].append(row)

    sample = []
    for question_type in sorted(groups):
        group = sorted(groups[question_type], key=lambda row: row["question_id"])
        rng.shuffle(group)
        sample.extend(sorted(group[:per_type], key=lambda row: row["question_id"]))
    return sorted(sample, key=lambda row: (row["question_type"], row["question_id"]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-type", type=int, default=10, help="Questions per question type.")
    parser.add_argument("--all", action="store_true", help="Use all benchmark questions instead of a stratified sample.")
    parser.add_argument("--seed", type=int, default=17, help="Sampling seed.")
    parser.add_argument("--top-k", type=int, default=5, help="Evidence items per retrieved setting.")
    parser.add_argument("--max-evidence-chars", type=int, default=6000, help="Maximum evidence characters in prompt.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    benchmark = load_jsonl(BENCHMARK)
    sample = sorted(benchmark, key=lambda row: (row["question_type"], row["question_id"])) if args.all else select_sample(benchmark, args.per_type, args.seed)

    retrievals = {}
    for setting, path in SETTINGS.items():
        if path is not None:
            if not path.exists():
                raise FileNotFoundError(f"Missing retrieval file for {setting}: {path}")
            retrievals[setting] = {row["question_id"]: row for row in load_jsonl(path)}

    input_rows = []
    for item in sample:
        for setting in SETTINGS:
            if setting == "closed_book":
                evidence = []
            elif setting == "oracle_evidence":
                evidence = evidence_texts_from_benchmark(item, args.top_k)
            else:
                evidence = evidence_texts_from_retrieval(item["question_id"], retrievals[setting], args.top_k)
            system_prompt, prompt = build_prompt(setting, item["question"], evidence, args.max_evidence_chars)
            input_rows.append(
                {
                    "input_id": f"{item['question_id']}::{setting}",
                    "question_id": item["question_id"],
                    "setting": setting,
                    "question_type": item["question_type"],
                    "report_year": item.get("report_year"),
                    "is_answerable": item.get("is_answerable"),
                    "question": item["question"],
                    "gold_answer": item.get("answer", ""),
                    "gold_evidence_object_ids": [ev.get("object_id") for ev in item.get("evidence", [])],
                    "gold_evidence_pages": [ev.get("page") for ev in item.get("evidence", [])],
                    "provided_evidence": evidence,
                    "prompt_version": PROMPT_VERSION,
                    "system_prompt": system_prompt,
                    "prompt": prompt,
                }
            )

    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sample_path = SAMPLE_DIR / f"e2e_sample_{len(sample)}.jsonl"
    write_jsonl(sample_path, sample)
    write_jsonl(OUTPUT_DIR / "e2e_inputs.jsonl", input_rows)

    summary = {
        "sample_file": str(sample_path),
        "inputs_file": str((OUTPUT_DIR / "e2e_inputs.jsonl").relative_to(PROJECT_ROOT)),
        "sample_questions": len(sample),
        "input_rows": len(input_rows),
        "settings": list(SETTINGS),
        "sampling": "all" if args.all else "stratified",
        "per_type": None if args.all else args.per_type,
        "seed": args.seed,
        "top_k": args.top_k,
        "question_type_counts": dict(sorted(Counter(row["question_type"] for row in sample).items())),
    }
    (OUTPUT_DIR / "e2e_input_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
