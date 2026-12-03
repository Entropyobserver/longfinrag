"""Summarize the failure-aware RAG recovery experiment."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


DEFAULT_INPUT = Path("results/17_failure_aware_rag/recovery_verification.csv")
DEFAULT_SUMMARY_CSV = Path("results/17_failure_aware_rag/recovery_summary.csv")
DEFAULT_REPORT = Path("results/17_failure_aware_rag/failure_aware_rag_report.md")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pct(n: int, d: int) -> str:
    return f"{(100 * n / d):.1f}%" if d else "0.0%"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY_CSV)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    rows = read_csv(args.input)
    by_failure: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_scenario: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_recovery: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_family: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for row in rows:
        outcome = row["verification_outcome"]
        by_failure[row["baseline_failure_label"]][outcome] += 1
        by_failure[row["baseline_failure_label"]]["total"] += 1
        by_scenario[row["scenario"]][outcome] += 1
        by_scenario[row["scenario"]]["total"] += 1
        by_recovery[row["recovery_setting"]][outcome] += 1
        by_recovery[row["recovery_setting"]]["total"] += 1
        by_family[row.get("recovery_family", "unknown")][outcome] += 1
        by_family[row.get("recovery_family", "unknown")]["total"] += 1

    summary_rows = []
    for group_name, table in [
        ("by_original_failure", by_failure),
        ("by_scenario", by_scenario),
        ("by_recovery_setting", by_recovery),
        ("by_recovery_family", by_family),
    ]:
        for key, counts in sorted(table.items()):
            total = counts["total"]
            success = counts.get("success", 0)
            safe = counts.get("safe_abstention", 0)
            summary_rows.append(
                {
                    "group": group_name,
                    "key": key,
                    "total": total,
                    "success": success,
                    "safe_abstention": safe,
                    "failed": counts.get("failed", 0),
                    "unresolved_abstention": counts.get("unresolved_abstention", 0),
                    "recovery_success_rate": pct(success, total),
                    "safe_or_success_rate": pct(success + safe, total),
                }
            )

    args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()) if summary_rows else [])
        if summary_rows:
            writer.writeheader()
            writer.writerows(summary_rows)

    total = len(rows)
    successes = sum(1 for r in rows if r["verification_outcome"] == "success")
    safe = sum(1 for r in rows if r["verification_outcome"] == "safe_abstention")
    system_rows = [r for r in rows if r.get("recovery_family") == "system_recovery"]
    oracle_rows = [r for r in rows if r.get("recovery_family") == "oracle_upper_bound"]
    system_successes = sum(1 for r in system_rows if r["verification_outcome"] == "success")
    oracle_successes = sum(1 for r in oracle_rows if r["verification_outcome"] == "success")
    lines = [
        "# Failure-Aware RAG Recovery Report",
        "",
        "This is an offline diagnostic extension built from existing LongFinRAG safety-audit outputs. It does not make new model calls.",
        "",
        "## Overall",
        "",
        f"- Failure cases evaluated: {total}",
        f"- Recovered to no-failure answer, all recovery sources: {successes} ({pct(successes, total)})",
        f"- System recovery successes over all baseline failures: {system_successes}/{total} ({pct(system_successes, total)})",
        f"- System recovery precision among attempted system recoveries: {system_successes}/{len(system_rows)} ({pct(system_successes, len(system_rows))})",
        f"- Oracle upper-bound successes: {oracle_successes}/{len(oracle_rows)} ({pct(oracle_successes, len(oracle_rows))})",
        f"- Safe or recovered outcome: {successes + safe} ({pct(successes + safe, total)})",
        "",
        "## Interpretation",
        "",
        "A recovery success means that an alternative evidence setting for the same question already produced a reviewed or rule-labeled no-failure answer. System recovery excludes oracle evidence; oracle evidence is reported only as an upper bound. A safe abstention means the system blocks an unsafe answer instead of accepting it, but does not recover the answer itself.",
        "",
        "## Summary CSV",
        "",
        f"Detailed grouped results are saved to `{args.summary_csv}`.",
    ]
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "input": str(args.input),
                "summary_csv": str(args.summary_csv),
                "report": str(args.report),
                "rows": total,
                "recovery_success_rate": successes / total if total else 0.0,
                "system_recovered_over_all_failures": system_successes / total if total else 0.0,
                "system_recovery_success_rate": system_successes / len(system_rows) if system_rows else 0.0,
                "oracle_upper_bound_success_rate": oracle_successes / len(oracle_rows) if oracle_rows else 0.0,
                "safe_or_success_rate": (successes + safe) / total if total else 0.0,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
