"""Assign simple, interpretable quality flags to document objects."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
OBJECT_DIR = PROJECT_ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "04_objects"
RESULT_DIR = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "04_objects"


def update_file(path: Path) -> None:
    if not path.exists():
        return
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        flags = set(row.get("quality_flags", []))
        if row.get("object_type") in {"paragraph", "heading"}:
            flags.add("native_text")
        if row.get("object_type") == "table":
            flags.add("table_structure_candidate")
        if row.get("include_in_retrieval"):
            flags.add("include_in_retrieval")
        row["quality_flags"] = sorted(flags)
        rows.append(row)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_summary() -> dict:
    summary = {}
    for path in sorted(OBJECT_DIR.glob("*.jsonl")):
        rows = 0
        object_types = Counter()
        include = Counter()
        flags = Counter()
        documents = set()
        pages = set()

        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rows += 1
            object_types[row.get("object_type", "")] += 1
            include[str(row.get("include_in_retrieval"))] += 1
            documents.add(row.get("document_id"))
            pages.add((row.get("document_id"), row.get("page")))
            for flag in row.get("quality_flags", []):
                flags[flag] += 1

        summary[path.name] = {
            "rows": rows,
            "documents": len(documents),
            "pages": len(pages),
            "object_types": dict(object_types),
            "include_in_retrieval": dict(include),
            "quality_flags": dict(flags),
        }
    return summary


def main() -> None:
    for name in [
        "page_objects.jsonl",
        "block_objects.jsonl",
        "paragraph_objects.jsonl",
        "table_objects.jsonl",
        "figure_candidates.jsonl",
        "all_document_objects.jsonl",
    ]:
        update_file(OBJECT_DIR / name)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULT_DIR / "document_object_summary.json"
    summary_path.write_text(json.dumps(build_summary(), indent=2), encoding="utf-8")
    print(f"Updated quality flags in {OBJECT_DIR}")
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()



