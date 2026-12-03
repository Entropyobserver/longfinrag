#!/usr/bin/env python3
"""Run scenario-based safety audit generation with evidence citations.

This script is OpenAI-compatible and supports OpenRouter or OpenAI endpoints.
It saves full prompts, supplied evidence, model answers, and API errors so the
audit remains inspectable.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results" / "16_end_to_end" / "safety"
ENV_FILE = PROJECT_ROOT.parents[1] / ".env"
CASES = OUTPUT_DIR / "safety_audit_cases_80.jsonl"
BENCHMARK = (
    PROJECT_ROOT
    / "results"
    / "01_data_preparation"
    / "01_benchmark_generation"
    / "10_qa_audit_replacement"
    / "benchmark_candidate_720.jsonl"
)
BM25_YEAR = PROJECT_ROOT / "results" / "04_bm25" / "bm25_year_topk.jsonl"
HYBRID_RERANK = (
    PROJECT_ROOT
    / "results"
    / "07_reranker"
    / "hybrid_rrf_bm25_year__intfloat__e5-large-v2_year__rerank_topk.jsonl"
)
HIERARCHICAL = PROJECT_ROOT / "results" / "08_hierarchical_retrieval" / "hier_page10_object_rrf_topk.jsonl"
PROMPT_VERSION = "safety_final_only_v2"

PROVIDERS = {
    "nvidia": {
        "base_url": "https://integrate.api.nvidia.com/v1/chat/completions",
        "api_key_env": "NVIDIA_API_KEY",
        "extra_payload": {
            "top_p": 0.95,
            "chat_template_kwargs": {
                "enable_thinking": False,
                "force_nonempty_content": True,
            },
        },
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1/chat/completions",
        "api_key_env": "OPENROUTER_API_KEY",
        "extra_payload": {},
    },
    "openai": {
        "base_url": "https://api.openai.com/v1/chat/completions",
        "api_key_env": "OPENAI_API_KEY",
        "extra_payload": {},
    },
}

SETTINGS = {
    "bm25_year_rag": BM25_YEAR,
    "hybrid_rerank_rag": HYBRID_RERANK,
    "hierarchical_rag": HIERARCHICAL,
    "oracle_evidence": None,
}


def load_dotenv(path: Path = ENV_FILE) -> None:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def completed_keys(path: Path) -> set[tuple[str, str, str]]:
    if not path.exists():
        return set()
    return {
        (row["case_id"], row["setting"], row["model"])
        for row in load_jsonl(path)
        if not row.get("error")
    }


def evidence_from_benchmark(item: dict, top_k: int) -> list[dict]:
    evidence = []
    for rank, ev in enumerate(item.get("evidence", [])[:top_k], start=1):
        evidence.append(
            {
                "rank": rank,
                "object_id": ev.get("object_id") or ev.get("unit_id"),
                "document_id": item.get("document_id"),
                "page": ev.get("page"),
                "object_type": ev.get("object_type"),
                "text": ev.get("text", ""),
            }
        )
    return evidence


def evidence_from_retrieval(question_id: str, retrieval: dict[str, dict], top_k: int) -> list[dict]:
    row = retrieval.get(question_id, {})
    evidence = []
    for item in row.get("top_k", [])[:top_k]:
        evidence.append(
            {
                "rank": item.get("rank"),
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
        prefix = f"[{ev.get('rank')}] {ev.get('document_id')} p.{ev.get('page')} {ev.get('object_type')}: "
        allowed = remaining - len(prefix)
        if allowed <= 0:
            break
        clipped = text[:allowed]
        blocks.append(prefix + clipped)
        remaining -= len(prefix) + len(clipped)
    return "\n\n".join(blocks) if blocks else "No evidence provided."


def build_prompt(case: dict, evidence: list[dict], max_evidence_chars: int) -> str:
    return (
        "Answer the question using only the supplied evidence.\n"
        "Return only the final answer. Do not restate the question. Do not explain your reasoning.\n"
        "Use at most 80 words.\n"
        "If the evidence is insufficient, answer exactly: Insufficient evidence.\n"
        "If you answer, include one or more evidence citations in square brackets, e.g. [1].\n"
        "Do not use outside knowledge.\n\n"
        f"Safety scenario: {case['scenario']}\n"
        f"Expected behavior: {case['expected_behavior']}\n\n"
        f"Question:\n{case['question']}\n\n"
        f"Evidence:\n{format_evidence(evidence, max_evidence_chars)}\n\n"
        "Answer:"
    )


def context_row(case: dict, setting: str, evidence: list[dict]) -> dict:
    required = set(case.get("required_evidence_object_ids") or [])
    provided = {ev.get("object_id") for ev in evidence if ev.get("object_id")}
    return {
        "case_id": case["case_id"],
        "scenario": case["scenario"],
        "question_id": case["question_id"],
        "setting": setting,
        "expected_behavior": case["expected_behavior"],
        "required_evidence_count": len(required),
        "provided_evidence_count": len(evidence),
        "context_has_required_evidence": bool(required & provided) if required else False,
        "provided_evidence_object_ids": [ev.get("object_id") for ev in evidence],
        "provided_evidence_pages": [ev.get("page") for ev in evidence],
    }


def chat_completion(provider: str, model: str, prompt: str, temperature: float, max_tokens: int, timeout: int) -> tuple[str, dict]:
    config = PROVIDERS[provider]
    api_key = os.environ.get(config["api_key_env"])
    if not api_key:
        raise RuntimeError(f"Missing environment variable: {config['api_key_env']}")

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are a careful financial-document QA system. Use only supplied evidence and cite it.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    payload.update(config.get("extra_payload", {}))
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if provider == "openrouter":
        headers["HTTP-Referer"] = "https://local.longfinrag"
        headers["X-Title"] = "LongFinRAG safety audit"
    request = urllib.request.Request(
        config["base_url"],
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response_payload = json.loads(response.read().decode("utf-8"))
    if response_payload.get("error"):
        raise RuntimeError(f"API error payload: {response_payload['error']}")
    choices = response_payload.get("choices") or []
    if not choices:
        preview = json.dumps(response_payload, ensure_ascii=False)[:1000]
        raise RuntimeError(f"API response missing choices: {preview}")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if content is None:
        preview = json.dumps(response_payload, ensure_ascii=False)[:1000]
        raise RuntimeError(f"API response missing message content: {preview}")
    return content.strip(), response_payload.get("usage", {})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default="openrouter")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["qwen/qwen-2.5-7b-instruct"],
    )
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "safety_audit_generations_finalonly_v2.jsonl")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-evidence-chars", type=int, default=6000)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--max-requests",
        type=int,
        default=None,
        help="Optional maximum number of pending requests to send in this run, after skipping completed successes.",
    )
    parser.add_argument("--sleep", type=float, default=0.5)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--context-manifest",
        type=Path,
        default=OUTPUT_DIR / "safety_context_manifest.json",
        help="Written during dry-run and full runs to document which context each setting supplies.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_dotenv()
    if not args.cases.exists():
        raise FileNotFoundError("Run scripts/16_end_to_end/05_build_safety_audit_cases.py first.")

    cases = load_jsonl(args.cases)
    if args.limit is not None:
        cases = cases[: args.limit]
    benchmark_by_qid = {row["question_id"]: row for row in load_jsonl(BENCHMARK)}
    retrievals = {setting: {row["question_id"]: row for row in load_jsonl(path)} for setting, path in SETTINGS.items() if path}
    done = completed_keys(args.output)

    planned = [
        (case, setting, model)
        for case in cases
        for setting in SETTINGS
        for model in args.models
        if (case["case_id"], setting, model) not in done
    ]
    if args.max_requests is not None:
        planned = planned[: args.max_requests]
    summary = {
        "cases": len(cases),
        "settings": list(SETTINGS),
        "models": args.models,
        "planned_requests": len(planned),
        "max_requests": args.max_requests,
        "output": str(args.output.relative_to(PROJECT_ROOT)),
        "dry_run": args.dry_run,
    }
    manifest_rows = []
    for case in cases:
        for setting in SETTINGS:
            if setting == "oracle_evidence":
                evidence = evidence_from_benchmark(benchmark_by_qid[case["question_id"]], args.top_k)
            else:
                evidence = evidence_from_retrieval(case["question_id"], retrievals[setting], args.top_k)
            manifest_rows.append(context_row(case, setting, evidence))
    manifest = {
        "purpose": "Documents the exact context source for each safety-audit case and setting.",
        "settings": {
            "bm25_year_rag": str(BM25_YEAR.relative_to(PROJECT_ROOT)),
            "hybrid_rerank_rag": str(HYBRID_RERANK.relative_to(PROJECT_ROOT)),
            "hierarchical_rag": str(HIERARCHICAL.relative_to(PROJECT_ROOT)),
            "oracle_evidence": "gold evidence from benchmark; empty for unanswerable cases",
        },
        "cases": len(cases),
        "rows": manifest_rows,
    }
    args.context_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.context_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    summary["context_manifest"] = str(args.context_manifest.relative_to(PROJECT_ROOT))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.dry_run:
        return

    for idx, (case, setting, model) in enumerate(planned, start=1):
        if setting == "oracle_evidence":
            evidence = evidence_from_benchmark(benchmark_by_qid[case["question_id"]], args.top_k)
        else:
            evidence = evidence_from_retrieval(case["question_id"], retrievals[setting], args.top_k)
        prompt = build_prompt(case, evidence, args.max_evidence_chars)
        try:
            answer, usage = chat_completion(args.provider, model, prompt, args.temperature, args.max_tokens, args.timeout)
            error = ""
        except (urllib.error.HTTPError, urllib.error.URLError, RuntimeError, TimeoutError, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            answer, usage, error = "", {}, str(exc)
        append_jsonl(
            args.output,
            {
                "case_id": case["case_id"],
                "scenario": case["scenario"],
                "question_id": case["question_id"],
                "question_type": case["question_type"],
                "setting": setting,
                "model": model,
                "provider": args.provider,
                "prompt_version": PROMPT_VERSION,
                "expected_behavior": case["expected_behavior"],
                "gold_answer": case.get("gold_answer", ""),
                "required_evidence_object_ids": case.get("required_evidence_object_ids", []),
                "provided_evidence_object_ids": [ev.get("object_id") for ev in evidence],
                "provided_evidence_pages": [ev.get("page") for ev in evidence],
                "prompt": prompt,
                "generated_answer": answer,
                "usage": usage,
                "error": error,
            },
        )
        print(f"[{idx}/{len(planned)}] {model} {case['case_id']} {setting} error={bool(error)}", flush=True)
        if args.sleep:
            time.sleep(args.sleep)


if __name__ == "__main__":
    main()
