#!/usr/bin/env python3
"""Audit project scripts for syntax, CLI startup, and release-safety issues."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
IS_PUBLIC_SNAPSHOT = (ROOT / "data/longfinrag_v1.0.jsonl").is_file()
OUTPUT = (
    ROOT / "results/aggregate/script_audit.json"
    if IS_PUBLIC_SNAPSHOT
    else ROOT / "release/script_audit.json"
)
LOCAL_PATH = re.compile(r"(?:\b[A-Za-z]:\\[^\\\n]+\\|/Users/[^/\s]+/|/home/[^/\s]+/)")
SECRET = re.compile(
    r"(?:api[_ -]?key|token|secret|password)\s*[:=]\s*['\"](?!<|your[_ -]|\$\{)[A-Za-z0-9_-]{16,}",
    re.IGNORECASE,
)


def has_main_guard(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Name)
            and test.left.id == "__name__"
            and any(isinstance(item, ast.Constant) and item.value == "__main__" for item in test.comparators)
        ):
            return True
    return False


def imports_argparse(tree: ast.AST) -> bool:
    return any(
        (isinstance(node, ast.Import) and any(alias.name == "argparse" for alias in node.names))
        or (isinstance(node, ast.ImportFrom) and node.module == "argparse")
        for node in ast.walk(tree)
    )


def audit_file(path: Path) -> dict[str, object]:
    relative = path.relative_to(ROOT).as_posix()
    text = path.read_text(encoding="utf-8-sig")
    record: dict[str, object] = {
        "file": relative,
        "archived": "_archive" in path.parts,
        "syntax": "ok",
        "main_guard": False,
        "cli_help": "not_applicable",
        "local_path_lines": [],
        "secret_lines": [],
    }
    try:
        tree = ast.parse(text, filename=relative)
    except SyntaxError as exc:
        record["syntax"] = f"line {exc.lineno}: {exc.msg}"
        return record

    record["main_guard"] = has_main_guard(tree)
    for line_number, line in enumerate(text.splitlines(), start=1):
        if path != Path(__file__).resolve() and LOCAL_PATH.search(line):
            record["local_path_lines"].append(line_number)
        if SECRET.search(line):
            record["secret_lines"].append(line_number)

    if imports_argparse(tree) and record["main_guard"]:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            completed = subprocess.run(
                [sys.executable, str(path), "--help"],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            record["cli_help"] = "ok" if completed.returncode == 0 else f"exit_{completed.returncode}"
            if completed.returncode != 0:
                record["cli_error"] = (completed.stderr or completed.stdout)[-1000:]
        except subprocess.TimeoutExpired:
            record["cli_help"] = "timeout"
    return record


def main() -> None:
    files = sorted(SCRIPTS.rglob("*.py"))
    records = [audit_file(path) for path in files]
    failures = [
        row
        for row in records
        if row["syntax"] != "ok"
        or row["cli_help"] not in {"ok", "not_applicable"}
        or row["local_path_lines"]
        or row["secret_lines"]
    ]
    report = {
        "python_files": len(records),
        "archived_files": sum(bool(row["archived"]) for row in records),
        "syntax_failures": sum(row["syntax"] != "ok" for row in records),
        "cli_scripts": sum(row["cli_help"] != "not_applicable" for row in records),
        "cli_failures": sum(row["cli_help"] not in {"ok", "not_applicable"} for row in records),
        "local_path_findings": sum(bool(row["local_path_lines"]) for row in records),
        "secret_findings": sum(bool(row["secret_lines"]) for row in records),
        "failures": failures,
        "files": records,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in {"files"}}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
