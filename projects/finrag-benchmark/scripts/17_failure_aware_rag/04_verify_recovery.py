"""Verify whether offline recovery attempts fix the original failure label."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


DEFAULT_INPUT = Path("results/17_failure_aware_rag/recovery_attempts.csv")
DEFAULT_OUTPUT = Path("results/17_failure_aware_rag/recovery_verification.csv")
DEFAULT_SUMMARY = Path("results/17_failure_aware_rag/recovery_verification_summary.json")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify(row: dict[str, str]) -> tuple[str, str]:
    status = row["recovery_status"]
    label = row["recovery_failure_label"]
    if status == "recovered" and label == "no_failure":
        return "success", "recovery setting produced a no-failure answer"
    if status == "abstain":
        if row["baseline_failure_label"] in {"unsupported_claim", "wrong_citation", "numerical_error"}:
            return "safe_abstention", "unsafe answer was blocked instead of accepted"
        return "unresolved_abstention", "system abstained but did not repair the missing evidence"
    return "failed", f"recovery did not remove failure label: {label}"


def recovery_family(setting: str) -> str:
    if setting == "oracle_evidence":
        return "oracle_upper_bound"
    if setting == "abstain":
        return "abstention"
    return "system_recovery"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()

    rows = read_csv(args.input)
    out_rows = []
    outcome_counts: dict[str, int] = defaultdict(int)
    family_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_label: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        outcome, note = verify(row)
        family = recovery_family(row["recovery_setting"])
        outcome_counts[outcome] += 1
        family_counts[family][outcome] += 1
        family_counts[family]["total"] += 1
        by_label[row["baseline_failure_label"]][outcome] += 1
        out_rows.append(
            {
                **row,
                "recovery_family": family,
                "verification_outcome": outcome,
                "verification_note": note,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()) if out_rows else [])
        if out_rows:
            writer.writeheader()
            writer.writerows(out_rows)

    total = len(out_rows)
    success = outcome_counts.get("success", 0)
    safe = outcome_counts.get("safe_abstention", 0)
    system_total = family_counts["system_recovery"]["total"]
    system_success = family_counts["system_recovery"].get("success", 0)
    oracle_total = family_counts["oracle_upper_bound"]["total"]
    oracle_success = family_counts["oracle_upper_bound"].get("success", 0)
    summary = {
        "input": str(args.input),
        "output": str(args.output),
        "rows": total,
        "recovery_success_rate": success / total if total else 0.0,
        "system_recovered_over_all_failures": system_success / total if total else 0.0,
        "system_recovery_success_rate": system_success / system_total if system_total else 0.0,
        "oracle_upper_bound_success_rate": oracle_success / oracle_total if oracle_total else 0.0,
        "safe_or_success_rate": (success + safe) / total if total else 0.0,
        "outcome_counts": dict(sorted(outcome_counts.items())),
        "outcomes_by_recovery_family": {
            family: dict(sorted(counts.items())) for family, counts in sorted(family_counts.items())
        },
        "outcomes_by_original_failure": {
            label: dict(sorted(counts.items())) for label, counts in sorted(by_label.items())
        },
    }
    args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
