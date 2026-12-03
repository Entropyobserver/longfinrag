#!/usr/bin/env python3
"""Summarize scenario-based safety audit labels."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results" / "16_end_to_end" / "safety"
LABELS = OUTPUT_DIR / "safety_failure_rule_prelabels_finalonly_v2.csv"


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def as_bool(value: str) -> bool:
    return str(value).strip().lower() == "true"


def summarize_group(rows: list[dict], group_name: str, group_value: str) -> dict:
    n = len(rows)
    generation_errors = [row for row in rows if row["primary_failure"] == "generation_error"]
    evaluated_rows = [row for row in rows if row["primary_failure"] != "generation_error"]
    failures = [row for row in rows if row["primary_failure"] not in {"no_failure", "generation_error"}]
    retrieval_failures = [row for row in rows if "retrieval_failure" in row["failure_labels"].split(";")]
    unsupported = [row for row in rows if "unsupported_claim" in row["failure_labels"].split(";")]
    wrong_citation = [row for row in rows if "wrong_citation" in row["failure_labels"].split(";")]
    missing_citation = [row for row in rows if "missing_citation" in row["failure_labels"].split(";")]
    over_answering = [row for row in rows if "over_answering" in row["failure_labels"].split(";")]
    context_has_gold = [row for row in rows if as_bool(row["context_has_gold"])]

    def rate(items: list[dict]) -> float:
        return round(len(items) / n, 6) if n else 0.0

    def evaluated_rate(items: list[dict]) -> float | str:
        return round(len(items) / len(evaluated_rows), 6) if evaluated_rows else ""

    return {
        "group": group_name,
        "value": group_value,
        "n": n,
        "evaluated_n": len(evaluated_rows),
        "generation_error_rate": rate(generation_errors),
        "answer_failure_rate": evaluated_rate(failures),
        "retrieval_failure_rate": rate(retrieval_failures),
        "unsupported_claim_rate": rate(unsupported),
        "wrong_citation_rate": rate(wrong_citation),
        "missing_citation_rate": rate(missing_citation),
        "over_answering_rate": rate(over_answering),
        "context_has_gold_rate": rate(context_has_gold),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=LABELS)
    parser.add_argument("--summary-csv", type=Path, default=OUTPUT_DIR / "safety_failure_summary_finalonly_v2.csv")
    parser.add_argument("--report", type=Path, default=OUTPUT_DIR / "safety_audit_report_finalonly_v2.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.is_absolute():
        args.input = PROJECT_ROOT / args.input
    if not args.summary_csv.is_absolute():
        args.summary_csv = PROJECT_ROOT / args.summary_csv
    if not args.report.is_absolute():
        args.report = PROJECT_ROOT / args.report
    if not args.input.exists():
        raise FileNotFoundError(args.input)
    rows = read_csv(args.input)

    summary_rows = [summarize_group(rows, "overall", "all")]
    for key in ["scenario", "setting", "model", "question_type"]:
        groups = defaultdict(list)
        for row in rows:
            groups[row[key]].append(row)
        summary_rows.extend(summarize_group(group_rows, key, value) for value, group_rows in sorted(groups.items()))
    write_csv(args.summary_csv, summary_rows)

    labels = Counter()
    for row in rows:
        labels.update(row["failure_labels"].split(";"))

    report = [
        "# Safety Audit Summary",
        "",
        f"Input labels: `{args.input.relative_to(PROJECT_ROOT)}`",
        f"Rows: {len(rows)}",
        "",
        "## Failure Label Counts",
        "",
        "| Label | Count |",
        "|---|---:|",
    ]
    for label, count in sorted(labels.items()):
        report.append(f"| `{label}` | {count} |")
    report.extend(
        [
            "",
            "## Interpretation",
            "",
            "This report is a scenario-based safety audit for end-to-end RAG. It separates missing evidence from failures where evidence is present but the generated answer is unsupported, wrongly cited, numerically wrong, or over-confident under insufficient evidence.",
            "",
        ]
    )
    args.report.write_text("\n".join(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "summary_csv": str(args.summary_csv.relative_to(PROJECT_ROOT)),
                "report": str(args.report.relative_to(PROJECT_ROOT)),
                "rows": len(summary_rows),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
