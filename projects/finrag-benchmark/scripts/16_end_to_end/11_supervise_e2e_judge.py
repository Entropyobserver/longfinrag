#!/usr/bin/env python3
"""Keep resuming semantic judging until every benchmark question is judged."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUTS = PROJECT_ROOT / "results" / "16_end_to_end" / "qa" / "inputs" / "e2e_inputs.jsonl"
OUTPUT = PROJECT_ROOT / "results" / "16_end_to_end" / "qa" / "evaluation" / "e2e_judgments_v3.jsonl"
JUDGE = Path(__file__).with_name("10_run_e2e_judge.py")
LOG = PROJECT_ROOT / "results" / "16_end_to_end" / "logs" / "e2e_judge_supervisor_v3.log"


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def target_count() -> int:
    return len({row["question_id"] for row in load_jsonl(INPUTS)})


def success_count() -> int:
    return len({row["question_id"] for row in load_jsonl(OUTPUT) if not row.get("error")})


def log(message: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    with LOG.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{timestamp} {message}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("openrouter", "nvidia"), default="openrouter")
    parser.add_argument("--model", default="meta-llama/llama-3.3-70b-instruct")
    parser.add_argument("--sleep", type=float, default=12.0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--retries", type=int, default=6)
    parser.add_argument("--round-delay", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target = target_count()
    round_number = 0
    while True:
        completed = success_count()
        log(f"status success={completed} target={target}")
        if completed >= target:
            log("complete")
            return

        round_number += 1
        command = [
            sys.executable,
            "-u",
            str(JUDGE),
            "--provider",
            args.provider,
            "--model",
            args.model,
            "--sleep",
            str(args.sleep),
            "--workers",
            str(args.workers),
            "--timeout",
            "180",
            "--retries",
            str(args.retries),
            "--max-tokens",
            "2000",
        ]
        log(f"starting completion round={round_number} missing={target - completed}")
        with LOG.open("a", encoding="utf-8", newline="\n") as handle:
            subprocess.run(command, cwd=PROJECT_ROOT, stdout=handle, stderr=subprocess.STDOUT, check=False)
        new_completed = success_count()
        log(f"finished completion round={round_number} success={new_completed}")
        if new_completed < target:
            time.sleep(args.round_delay)


if __name__ == "__main__":
    main()
