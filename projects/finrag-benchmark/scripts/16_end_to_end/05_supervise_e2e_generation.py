#!/usr/bin/env python3
"""Keep resuming end-to-end generation until every input has a success."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT_ROOT / "results" / "16_end_to_end" / "qa" / "generations" / "e2e_generations_final_v2.jsonl"
INPUTS = PROJECT_ROOT / "results" / "16_end_to_end" / "qa" / "inputs" / "e2e_inputs.jsonl"
GENERATOR = Path(__file__).with_name("02_run_e2e_generation.py")
LOG = PROJECT_ROOT / "results" / "16_end_to_end" / "logs" / "e2e_completion_rounds.log"


def process_exists(pid: int) -> bool:
    result = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
        capture_output=True,
        text=True,
        check=False,
    )
    return f'"{pid}"' in result.stdout


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def success_count(path: Path) -> int:
    return len({(row["input_id"], row["model"]) for row in load_jsonl(path) if not row.get("error")})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-pid", type=int, default=None)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--round-delay", type=int, default=300)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--sleep", type=float, default=12.0)
    parser.add_argument("--retries", type=int, default=6)
    return parser.parse_args()


def log(message: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    with LOG.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{timestamp} {message}\n")


def main() -> None:
    args = parse_args()
    target = len(load_jsonl(INPUTS))
    if args.wait_pid:
        log(f"waiting for active generator pid={args.wait_pid}")
        while process_exists(args.wait_pid):
            time.sleep(args.poll_seconds)

    round_number = 0
    while True:
        completed = success_count(OUTPUT)
        log(f"status success={completed} target={target}")
        if completed >= target:
            log("complete")
            return

        round_number += 1
        command = [
            sys.executable,
            "-u",
            str(GENERATOR),
            "--workers",
            str(args.workers),
            "--sleep",
            str(args.sleep),
            "--timeout",
            "180",
            "--retries",
            str(args.retries),
        ]
        log(f"starting completion round={round_number} missing={target - completed}")
        with LOG.open("a", encoding="utf-8", newline="\n") as handle:
            subprocess.run(command, cwd=PROJECT_ROOT, stdout=handle, stderr=subprocess.STDOUT, check=False)
        new_completed = success_count(OUTPUT)
        log(f"finished completion round={round_number} success={new_completed}")
        if new_completed < target:
            time.sleep(args.round_delay)


if __name__ == "__main__":
    main()
