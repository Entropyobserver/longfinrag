"""Summarize manual recovery-review labels.

Before manual labels are filled, this script reports how many rows are still
pending. After review, it summarizes final outcomes and agreement with the
script verification labels.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


DEFAULT_INPUT = Path("results/17_failure_aware_rag/recovery_review_38.csv")
DEFAULT_OUTPUT = Path("results/17_failure_aware_rag/recovery_review_summary.json")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rows = read_csv(args.input)
    pending = 0
    outcome_counts: dict[str, int] = defaultdict(int)
    label_counts: dict[str, int] = defaultdict(int)
    agreement_counts: dict[str, int] = defaultdict(int)
    normalized_agreement_counts: dict[str, int] = defaultdict(int)
    by_family: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for row in rows:
        reviewed = row.get("reviewer_final_outcome", "").strip()
        if not reviewed:
            pending += 1
            continue
        outcome_counts[reviewed] += 1
        label = row.get("reviewer_failure_label", "").strip() or "not_applicable"
        label_counts[label] += 1
        agreement = "agree" if reviewed == row.get("script_verification_outcome", "") else "disagree"
        agreement_counts[agreement] += 1
        script_outcome = row.get("script_verification_outcome", "")
        family = row.get("recovery_family", "")
        normalized_agrees = reviewed == script_outcome or (
            family == "oracle_upper_bound" and script_outcome == "success" and reviewed == "oracle_only"
        )
        normalized_agreement_counts["agree" if normalized_agrees else "disagree"] += 1
        by_family[row.get("recovery_family", "unknown")][reviewed] += 1
        by_family[row.get("recovery_family", "unknown")]["total"] += 1

    reviewed_total = len(rows) - pending
    summary = {
        "input": str(args.input),
        "rows": len(rows),
        "reviewed_rows": reviewed_total,
        "pending_rows": pending,
        "script_outcome_counts": dict(
            sorted(
                {
                    outcome: sum(1 for row in rows if row.get("script_verification_outcome") == outcome)
                    for outcome in {row.get("script_verification_outcome", "") for row in rows}
                }.items()
            )
        ),
        "reviewer_outcome_counts": dict(sorted(outcome_counts.items())),
        "reviewer_failure_label_counts": dict(sorted(label_counts.items())),
        "reviewer_vs_script_agreement": dict(sorted(agreement_counts.items())),
        "reviewer_vs_script_normalized_agreement": dict(sorted(normalized_agreement_counts.items())),
        "reviewer_outcomes_by_recovery_family": {
            family: dict(sorted(counts.items())) for family, counts in sorted(by_family.items())
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
