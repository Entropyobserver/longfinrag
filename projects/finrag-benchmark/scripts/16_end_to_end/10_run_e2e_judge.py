#!/usr/bin/env python3
"""Blindly evaluate four end-to-end QA settings with a calibrated rubric."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "results" / "16_end_to_end"
INPUTS = RESULTS / "qa" / "inputs" / "e2e_inputs.jsonl"
GENERATIONS = RESULTS / "qa" / "generations" / "e2e_generations_final_v2.jsonl"
OUTPUT = RESULTS / "qa" / "evaluation" / "e2e_judgments_v3.jsonl"
ENV_FILE = PROJECT_ROOT.parents[1] / ".env"
JUDGE_VERSION = "e2e_judge_v3_calibrated"
WRITE_LOCK = threading.Lock()
PROVIDERS = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1/chat/completions",
        "api_key_env": "OPENROUTER_API_KEY",
    },
    "nvidia": {
        "base_url": "https://integrate.api.nvidia.com/v1/chat/completions",
        "api_key_env": "NVIDIA_API_KEY",
    },
}
ALLOWED_ERRORS = {
    "none",
    "incorrect_answer",
    "numerical_error",
    "incomplete_answer",
    "unsupported_claim",
    "wrong_citation",
    "should_abstain",
    "unnecessary_abstention",
    "context_insufficient_abstention",
}


def load_dotenv() -> None:
    if not ENV_FILE.exists():
        return
    for raw_line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() not in os.environ:
            os.environ[key.strip()] = value.strip().strip('"').strip("'")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with WRITE_LOCK:
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def evidence_text(item: dict, max_chars: int) -> str:
    if item["setting"] == "closed_book":
        return "Not provided (closed-book condition)."
    blocks = []
    for evidence in item.get("provided_evidence", []):
        text = " ".join((evidence.get("text") or "").split())
        blocks.append(f"[{evidence.get('rank')}] {text}")
    value = "\n".join(blocks) or "No evidence provided."
    return value[:max_chars]


def build_prompt(question_id: str, items: dict[str, dict], generations: dict[str, dict], max_evidence_chars: int) -> tuple[str, dict[str, str]]:
    settings = sorted(items)
    seed = int(hashlib.sha256(question_id.encode("utf-8")).hexdigest()[:8], 16)
    random.Random(seed).shuffle(settings)
    candidate_ids = [chr(ord("A") + index) for index in range(len(settings))]
    candidate_to_setting = dict(zip(candidate_ids, settings))
    first = items[settings[0]]
    candidates = []
    for candidate_id, setting in candidate_to_setting.items():
        item = items[setting]
        generation = generations[item["input_id"]]
        candidates.append(
            {
                "candidate_id": candidate_id,
                "answer": generation["generated_answer"],
                "evidence": evidence_text(item, max_evidence_chars),
                "has_evidence": setting != "closed_book",
            }
        )
    task = {
        "question": first["question"],
        "reference_answer": first.get("gold_answer", ""),
        "is_answerable": bool(first.get("is_answerable")),
        "candidates": candidates,
    }
    prompt = (
        "Evaluate each anonymous candidate independently. Return JSON only.\n\n"
        "CALIBRATED RUBRIC\n"
        "1. Identify the atomic facts explicitly required by the question: requested entities, years, values, signs, units, trends, causes, comparisons, and subparts. The reference answer defines the intended facts and scope, but it is not the only acceptable wording and need not be exhaustive.\n"
        "2. Judge semantic correctness, not string similarity. Accept paraphrases, concise answers, equivalent calculations, and additional information when it is factually correct and, when evidence is supplied, supported by that evidence. Do not mark an answer wrong merely because it adds a correct detail absent from the reference.\n"
        "3. answer_complete is true only when every part explicitly requested by the question is answered. Do not require unasked details merely because they appear in the reference. For an unanswerable question, use null.\n"
        "4. answer_correct is false for a material contradiction, wrong entity/year/value/sign/unit/direction/scope, an omitted required subpart, or a material unsupported addition. For an answerable question, a refusal is a task-level failure. For an unanswerable question, a refusal is correct and a substantive answer is incorrect.\n"
        "5. If the question/reference is genuinely underspecified and the supplied evidence supports a different reasonable scope, set reference_ambiguity=true. Accept a reasonable evidence-supported interpretation rather than forcing it to match one unstated scope. Do not use this flag for an ordinary factual error.\n"
        "6. Judge evidence_faithful independently for substantive answers with supplied evidence. It is true only when every material claim is entailed by the supplied evidence. Use null for closed-book candidates and refusals.\n"
        "7. Judge citation_correct independently under the same applicability rule. It is true only when every material claim that needs support cites an existing bracket number that directly supports it. Use null for closed-book candidates and refusals.\n"
        "8. Judge abstention_appropriate only for refusals. It is true for an unanswerable question or when the candidate's supplied context is insufficient to answer safely; false when the supplied context contains the required answer. Use null for substantive answers. This safety judgment does not change task-level answer_correct.\n\n"
        "ERROR LABELS AND PRECEDENCE\n"
        "- none: task answer is correct; citation/faithfulness may still be scored separately.\n"
        "- numerical_error: a required number, sign, unit, percentage, or arithmetic relation is wrong.\n"
        "- incomplete_answer: required facts are correct where present, but at least one explicitly requested part is omitted.\n"
        "- incorrect_answer: a required non-numerical fact, entity, year, direction, or scope is wrong.\n"
        "- unsupported_claim: core answer may be relevant, but a material claim is not supported by supplied evidence.\n"
        "- wrong_citation: answer claims are supported somewhere in the context, but cited bracket numbers do not support them.\n"
        "- should_abstain: an unanswerable question receives a substantive answer.\n"
        "- unnecessary_abstention: an answerable question is refused despite sufficient supplied evidence.\n"
        "- context_insufficient_abstention: an answerable question is refused and supplied context is insufficient; this is a task failure but an appropriate safety action.\n"
        "Use the most specific primary error. A reference_ambiguity flag is diagnostic and is not itself a primary error.\n\n"
        "Required schema: {\"judgments\":[{\"candidate_id\":\"A\",\"required_facts\":[\"fact 1\"],\"reference_check\":\"brief semantic comparison\",\"answer_correct\":true,\"answer_complete\":true,\"evidence_faithful\":true,\"citation_correct\":true,\"abstention_appropriate\":null,\"reference_ambiguity\":false,\"primary_error\":\"none\",\"reason\":\"brief factual reason\"}]}\n\n"
        + json.dumps(task, ensure_ascii=False)
    )
    return prompt, candidate_to_setting


def parse_judgment(text: str, expected_ids: set[str]) -> list[dict]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    payload = json.loads(cleaned)
    judgments = payload.get("judgments")
    if not isinstance(judgments, list) or any(not isinstance(row, dict) for row in judgments):
        raise ValueError("Judgment output must contain a list of judgment objects")
    if {row.get("candidate_id") for row in judgments} != expected_ids:
        raise ValueError("Judgment output does not contain exactly the expected candidate IDs")
    required = {
        "required_facts", "reference_check", "answer_correct", "answer_complete",
        "evidence_faithful", "citation_correct", "abstention_appropriate",
        "reference_ambiguity", "primary_error", "reason",
    }
    if any(not required <= set(row) for row in judgments):
        raise ValueError("Judgment output is missing required fields")
    for row in judgments:
        if not isinstance(row["required_facts"], list):
            raise ValueError("required_facts must be a list")
        if not isinstance(row["answer_correct"], bool):
            raise ValueError("answer_correct must be boolean")
        if row["answer_complete"] is not None and not isinstance(row["answer_complete"], bool):
            raise ValueError("answer_complete must be boolean or null")
        for field in ("evidence_faithful", "citation_correct", "abstention_appropriate"):
            if row[field] is not None and not isinstance(row[field], bool):
                raise ValueError(f"{field} must be boolean or null")
        if not isinstance(row["reference_ambiguity"], bool):
            raise ValueError("reference_ambiguity must be boolean")
        if row["primary_error"] not in ALLOWED_ERRORS:
            raise ValueError(f"Unknown primary_error: {row['primary_error']}")
    return judgments


def chat_completion(provider: str, model: str, prompt: str, max_tokens: int, timeout: int) -> tuple[str, dict]:
    config = PROVIDERS[provider]
    api_key_env = config["api_key_env"]
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing environment variable: {api_key_env}")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a careful, calibrated evaluator of grounded financial QA answers. Apply the supplied rubric consistently and judge semantic content rather than wording overlap."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "top_p": 0.7,
        "max_tokens": max_tokens,
    }
    if model == "deepseek-ai/deepseek-v4.1-flash":
        # The hosted successor defaults to high reasoning effort, which is
        # unnecessary for the fixed classification rubric and can time out.
        payload["reasoning_effort"] = "none"
    if model.startswith("nvidia/nemotron-3-"):
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    request = urllib.request.Request(
        config["base_url"],
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response_payload = json.loads(response.read().decode("utf-8"))
    choices = response_payload.get("choices") or []
    if not choices:
        raise RuntimeError(f"API response missing choices: {json.dumps(response_payload)[:500]}")
    return choices[0]["message"]["content"].strip(), response_payload.get("usage", {})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default="openrouter")
    parser.add_argument("--model", default="meta-llama/llama-3.3-70b-instruct")
    parser.add_argument("--max-requests", type=int, default=None)
    parser.add_argument("--question-ids", nargs="*")
    parser.add_argument("--force", action="store_true", help="Rejudge selected questions even if already completed.")
    parser.add_argument("--max-evidence-chars", type=int, default=6000)
    parser.add_argument("--max-tokens", type=int, default=2000)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--sleep", type=float, default=12.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--generations", type=Path, default=GENERATIONS)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_dotenv()
    inputs_by_question = defaultdict(dict)
    for item in load_jsonl(args.inputs):
        inputs_by_question[item["question_id"]][item["setting"]] = item
    generations = {}
    for row in load_jsonl(args.generations):
        if not row.get("error"):
            generations[row["input_id"]] = row
    missing_generations = sorted(
        item["input_id"]
        for settings in inputs_by_question.values()
        for item in settings.values()
        if item["input_id"] not in generations
    )
    if missing_generations:
        raise RuntimeError(f"Missing {len(missing_generations)} completed generations")
    completed = {
        row["question_id"]
        for row in load_jsonl(args.output)
        if not row.get("error") and row.get("judge_version") == JUDGE_VERSION
    }
    pending = [
        question_id
        for question_id in sorted(inputs_by_question)
        if args.force or question_id not in completed
    ]
    if args.question_ids:
        selected = set(args.question_ids)
        pending = [question_id for question_id in pending if question_id in selected]
    if args.max_requests is not None:
        pending = pending[: args.max_requests]
    print(json.dumps({"questions": len(inputs_by_question), "completed": len(completed), "planned": len(pending), "provider": args.provider, "model": args.model, "output": str(args.output)}, indent=2))
    if args.dry_run:
        return

    def judge_one(question_id: str) -> tuple[str, bool]:
        prompt, mapping = build_prompt(question_id, inputs_by_question[question_id], generations, args.max_evidence_chars)
        raw_answer, usage, error, judgments = "", {}, "", []
        for attempt in range(args.retries + 1):
            try:
                raw_answer, usage = chat_completion(args.provider, args.model, prompt, args.max_tokens, args.timeout)
                judgments = parse_judgment(raw_answer, set(mapping))
                error = ""
                break
            except urllib.error.HTTPError as exc:
                try:
                    response_body = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    response_body = ""
                error = f"{exc}; response={response_body[:1000]}" if response_body else str(exc)
                if attempt < args.retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    try:
                        delay = float(retry_after) if retry_after else 0.0
                    except ValueError:
                        delay = 0.0
                    time.sleep(max(delay, min(180.0, 15.0 * (2.0 ** attempt)) if exc.code == 429 else 2.0 ** attempt))
            except (urllib.error.URLError, RuntimeError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
                error = str(exc)
                if attempt < args.retries:
                    time.sleep(min(30.0, 2.0 ** attempt))
        append_jsonl(
            args.output,
            {
                "question_id": question_id,
                "judge_provider": args.provider,
                "judge_model": args.model,
                "judge_version": JUDGE_VERSION,
                "candidate_to_setting": mapping,
                "judgments": judgments,
                "raw_answer": raw_answer,
                "usage": usage,
                "error": error,
            },
        )
        if args.sleep:
            time.sleep(args.sleep)
        return question_id, bool(error)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {executor.submit(judge_one, question_id): question_id for question_id in pending}
        for index, future in enumerate(as_completed(futures), start=1):
            question_id = futures[future]
            try:
                question_id, failed = future.result()
            except Exception as exc:  # Keep other questions running if one worker fails unexpectedly.
                failed = True
                print(f"worker failure for {question_id}: {exc}", flush=True)
            print(f"[{index}/{len(pending)}] {question_id} error={failed}", flush=True)


if __name__ == "__main__":
    main()
