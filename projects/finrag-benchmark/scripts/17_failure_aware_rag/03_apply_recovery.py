"""Apply offline recovery policies using already generated safety-audit settings."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


DEFAULT_CASES = Path("results/17_failure_aware_rag/failure_cases.jsonl")
DEFAULT_DETECTIONS = Path("results/17_failure_aware_rag/failure_detections.csv")
DEFAULT_OUTPUT = Path("results/17_failure_aware_rag/recovery_attempts.csv")
PASS_LABELS = {"no_failure"}


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def choose_recovery(case: dict) -> tuple[str, str, str]:
    alternatives = {alt["setting"]: alt for alt in case.get("available_alternatives", [])}
    for action in case["recommended_recovery_order"]:
        if action == "abstain":
            return "abstain", "abstain", "no generated recovery answer is trusted"
        alt = alternatives.get(action)
        if alt and alt["final_failure_label"] in PASS_LABELS:
            return action, "recovered", "alternative setting already has a reviewed/pass label"
    for action in case["recommended_recovery_order"]:
        if action != "abstain" and action in alternatives:
            alt = alternatives[action]
            return action, "not_recovered", f"best available setting still has label {alt['final_failure_label']}"
    return "abstain", "abstain", "no alternative setting is available"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--detections", type=Path, default=DEFAULT_DETECTIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    cases = {row["failure_case_id"]: row for row in read_jsonl(args.cases)}
    detections = read_csv(args.detections)

    out_rows = []
    status_counts: dict[str, int] = defaultdict(int)
    action_counts: dict[str, int] = defaultdict(int)
    for det in detections:
        case = cases[det["failure_case_id"]]
        recovery_setting, recovery_status, note = choose_recovery(case)
        recovery_label = "abstain"
        for alt in case.get("available_alternatives", []):
            if alt["setting"] == recovery_setting:
                recovery_label = alt["final_failure_label"]
                break
        status_counts[recovery_status] += 1
        action_counts[recovery_setting] += 1
        out_rows.append(
            {
                **det,
                "recovery_setting": recovery_setting,
                "recovery_failure_label": recovery_label,
                "recovery_status": recovery_status,
                "recovery_note": note,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()) if out_rows else [])
        if out_rows:
            writer.writeheader()
            writer.writerows(out_rows)

    summary = {
        "cases": str(args.cases),
        "detections": str(args.detections),
        "output": str(args.output),
        "rows": len(out_rows),
        "recovery_status_counts": dict(sorted(status_counts.items())),
        "recovery_setting_counts": dict(sorted(action_counts.items())),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
