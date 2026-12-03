#!/usr/bin/env python3
"""Run standard end-to-end QA generation via OpenAI-compatible chat APIs.

Examples:
  OpenRouter:
    set OPENROUTER_API_KEY=...
    # or put OPENROUTER_API_KEY=... in .env
    python scripts/16_end_to_end/02_run_e2e_generation.py --provider openrouter \
      --models qwen/qwen-2.5-7b-instruct qwen/qwen-2.5-14b-instruct

  OpenAI:
    set OPENAI_API_KEY=...
    # or put OPENAI_API_KEY=... in .env
    python scripts/16_end_to_end/02_run_e2e_generation.py --provider openai \
      --models gpt-4.1-mini
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUTS = PROJECT_ROOT / "results" / "16_end_to_end" / "qa" / "inputs" / "e2e_inputs.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "results" / "16_end_to_end"
ENV_FILE = PROJECT_ROOT.parents[1] / ".env"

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


def load_dotenv(path: Path = ENV_FILE) -> None:
    """Load simple KEY=VALUE pairs from .env without overriding the shell."""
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


def completed_keys(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    keys = set()
    for row in load_jsonl(path):
        if not row.get("error"):
            keys.add((row["input_id"], row["model"]))
    return keys


def chat_completion(
    provider: str,
    model: str,
    prompt: str,
    system_prompt: str,
    temperature: float,
    max_tokens: int,
    timeout: int,
) -> tuple[str, dict]:
    config = PROVIDERS[provider]
    api_key = os.environ.get(config["api_key_env"])
    if not api_key:
        raise RuntimeError(f"Missing environment variable: {config['api_key_env']}")

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": system_prompt,
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    payload.update(config.get("extra_payload", {}))
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if provider == "openrouter":
        headers["HTTP-Referer"] = "https://local.longfinrag"
        headers["X-Title"] = "LongFinRAG end-to-end evaluation"

    request = urllib.request.Request(config["base_url"], data=data, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response_payload = json.loads(response.read().decode("utf-8"))
    if response_payload.get("error"):
        raise RuntimeError(f"API error payload: {response_payload['error']}")
    choices = response_payload.get("choices") or []
    if not choices:
        preview = json.dumps(response_payload, ensure_ascii=False)[:1000]
        raise RuntimeError(f"API response missing choices: {preview}")
    content = (choices[0].get("message") or {}).get("content")
    if content is None:
        preview = json.dumps(response_payload, ensure_ascii=False)[:1000]
        raise RuntimeError(f"API response missing message content: {preview}")
    return content, response_payload.get("usage", {})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default="nvidia")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["nvidia/nemotron-3-ultra-550b-a55b"],
        help="Model IDs for the selected provider.",
    )
    parser.add_argument("--input-file", type=Path, default=INPUTS)
    parser.add_argument(
        "--output-file",
        type=Path,
        default=OUTPUT_DIR / "qa" / "generations" / "e2e_generations_final_v2.jsonl",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None, help="Optional number of input rows to run.")
    parser.add_argument("--question-ids", nargs="*", help="Only run rows for these question IDs.")
    parser.add_argument("--settings", nargs="*", help="Only run these evidence settings.")
    parser.add_argument("--force", action="store_true", help="Rerun selected rows even if output already exists.")
    parser.add_argument("--max-requests", type=int, default=None, help="Maximum pending requests in this run.")
    parser.add_argument("--retries", type=int, default=3, help="Retries for transient API failures.")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent API requests.")
    parser.add_argument("--sleep", type=float, default=0.5, help="Seconds to sleep between requests.")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--dry-run", action="store_true", help="Print planned request count without calling APIs.")
    return parser.parse_args()


def generate_one(task: tuple[dict, str], args: argparse.Namespace) -> dict:
    row, model = task
    answer, usage, error = "", {}, ""
    for attempt in range(args.retries + 1):
        try:
            answer, usage = chat_completion(
                provider=args.provider,
                model=model,
                prompt=row["prompt"],
                system_prompt=row.get("system_prompt", "You are a careful financial question-answering system."),
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
            error = ""
            break
        except urllib.error.HTTPError as exc:
            error = str(exc)
            if attempt < args.retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    delay = float(retry_after) if retry_after else 0.0
                except ValueError:
                    delay = 0.0
                if exc.code == 429:
                    delay = max(delay, min(120.0, 15.0 * (2.0 ** attempt)))
                else:
                    delay = max(delay, min(30.0, 2.0 ** attempt))
                time.sleep(delay)
        except (urllib.error.URLError, RuntimeError, TimeoutError, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            error = str(exc)
            if attempt < args.retries:
                time.sleep(min(30.0, 2.0 ** attempt))
    if args.sleep:
        time.sleep(args.sleep)
    return {
        "input_id": row["input_id"],
        "question_id": row["question_id"],
        "setting": row["setting"],
        "question_type": row["question_type"],
        "is_answerable": row["is_answerable"],
        "model": model,
        "provider": args.provider,
        "prompt_version": row.get("prompt_version", ""),
        "prompt": row["prompt"],
        "provided_evidence": row.get("provided_evidence", []),
        "gold_answer": row.get("gold_answer", ""),
        "gold_evidence_object_ids": row.get("gold_evidence_object_ids", []),
        "generated_answer": answer if not error else "",
        "usage": usage if not error else {},
        "error": error,
    }


def main() -> None:
    args = parse_args()
    load_dotenv()
    if not args.input_file.exists():
        raise FileNotFoundError("Run scripts/16_end_to_end/01_build_e2e_inputs.py first.")

    rows = load_jsonl(args.input_file)
    if args.question_ids:
        selected = set(args.question_ids)
        rows = [row for row in rows if row["question_id"] in selected]
    if args.settings:
        selected_settings = set(args.settings)
        rows = [row for row in rows if row["setting"] in selected_settings]
    if args.limit is not None:
        rows = rows[: args.limit]
    done = completed_keys(args.output_file)
    planned = [
        (row, model)
        for row in rows
        for model in args.models
        if args.force or (row["input_id"], model) not in done
    ]
    if args.max_requests is not None:
        planned = planned[: args.max_requests]

    summary = {
        "provider": args.provider,
        "models": args.models,
        "input_rows": len(rows),
        "already_completed": len(done),
        "planned_requests": len(planned),
        "max_requests": args.max_requests,
        "workers": args.workers,
        "output_file": str(
            args.output_file.relative_to(PROJECT_ROOT)
            if args.output_file.is_relative_to(PROJECT_ROOT)
            else args.output_file
        ),
        "dry_run": args.dry_run,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.dry_run:
        return

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(generate_one, task, args) for task in planned]
        for idx, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            output = future.result()
            append_jsonl(args.output_file, output)
            print(
                f"[{idx}/{len(planned)}] {output['model']} {output['input_id']} error={bool(output['error'])}",
                flush=True,
            )


if __name__ == "__main__":
    main()
