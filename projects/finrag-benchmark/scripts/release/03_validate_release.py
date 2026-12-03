#!/usr/bin/env python3
"""Validate release counts, identifiers, answerability, and public text policy."""

from __future__ import annotations

import json
import csv
import re
from collections import Counter
from pathlib import Path

import jsonschema


ROOT = Path(__file__).resolve().parents[2]
IS_PUBLIC_SNAPSHOT = (ROOT / "data/longfinrag_v1.0.jsonl").is_file()
RELEASE_ROOT = ROOT if IS_PUBLIC_SNAPSHOT else ROOT / "release"
DATA = RELEASE_ROOT / "data/longfinrag_v1.0.jsonl"
SCHEMA = RELEASE_ROOT / "schema/benchmark.schema.json"
MANIFEST = (
    RELEASE_ROOT / "manifests/source_manifest.csv"
    if IS_PUBLIC_SNAPSHOT
    else RELEASE_ROOT / "source_manifest.csv"
)


def main() -> None:
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    for row in rows:
        validator.validate(row)
    assert len(rows) == 720
    assert len({row["question_id"] for row in rows}) == 720
    assert len({row["question"].strip().lower() for row in rows}) == 720
    counts = Counter(row["is_answerable"] for row in rows)
    assert counts == {True: 660, False: 60}
    for row in rows:
        question = row["question"].strip()
        assert question.endswith("?"), (row["question_id"], question)
        assert question[0].isupper() or question[0].isdigit(), (
            row["question_id"], question
        )
        assert not re.search(r"(?i)\b([a-z]+)\s+\1\b", question), (
            row["question_id"], question
        )
        assert not re.search(
            r"(?i)\b(?:corrected_question|original_question|question):",
            question,
        ), (row["question_id"], question)
        assert row["dataset_version"] == "1.0.0-rc2"
        assert all("text" not in item for item in row["evidence"])
        assert all("text" not in item for item in row["hard_negatives"])
        if row["is_answerable"]:
            assert row["evidence"]
        else:
            assert not row["evidence"]
            assert row["answer"] == "Insufficient evidence."

    manifest = list(csv.DictReader(MANIFEST.open(encoding="utf-8")))
    assert len(manifest) == 15
    assert {int(row["year"]) for row in manifest} == set(range(2010, 2025))
    assert len({row["document_id"] for row in manifest}) == 15
    for row in manifest:
        assert row["download_url"].startswith("https://cdn.sanity.io/")
        assert len(row["sha1"]) == 40
        assert len(row["sha256"]) == 64

    print(json.dumps({
        "items": len(rows),
        "answerable": counts[True],
        "unanswerable": counts[False],
        "schema": "valid",
        "manifest_reports": len(manifest),
        "status": "valid",
    }, indent=2))


if __name__ == "__main__":
    main()
