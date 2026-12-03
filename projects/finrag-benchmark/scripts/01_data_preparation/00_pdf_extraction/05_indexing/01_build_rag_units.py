"""Build a curated RAG retrieval corpus from document objects."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
OBJECTS = PROJECT_ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "04_objects" / "all_document_objects.jsonl"
OUT_DIR = PROJECT_ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "05_indexing"
RESULT_DIR = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "05_indexing"
RAG_UNITS = OUT_DIR / "rag_units.jsonl"
SUMMARY = RESULT_DIR / "rag_unit_summary.json"


KEEP_TYPES = {"paragraph", "heading", "table"}
DROP_PHRASES = {
    "annual report on form 20-f",
    "cover page",
    "document last updated",
    "table of contents",
    "signature page",
    "cross reference to form 20-f",
    "united states securities and exchange commission",
}


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def looks_like_toc(text: str, page: int, page_type: str) -> bool:
    if page_type != "front_matter" and page > 12:
        return False
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    flat = clean_text(text)
    numbered_entries = re.findall(r"\b\d+(?:\.\d+)*\s+[A-Za-z][A-Za-z ,/&()-]{2,80}\s+\d{1,3}\b", flat)
    if len(numbered_entries) >= 2:
        return True
    if len(lines) < 3:
        return False
    toc_lines = 0
    for line in lines:
        if re.search(r"\b\d+(\.\d+)*\s+.+\s+\d{1,3}$", line):
            toc_lines += 1
        elif re.search(r".+\s{2,}\d{1,3}$", line):
            toc_lines += 1
    return toc_lines >= 3 or toc_lines / max(1, len(lines)) >= 0.5


def is_cover_noise(text: str, page: int, page_type: str) -> bool:
    lowered = clean_text(text).lower()
    if page > 8 and page_type != "front_matter":
        return False
    return any(phrase in lowered for phrase in DROP_PHRASES)


def is_cross_reference_noise(text: str, page_type: str) -> bool:
    lowered = clean_text(text).lower()
    if page_type == "cross_reference":
        return True
    if "cross reference to form 20-f" in lowered:
        return True
    if "form 20-f" not in lowered:
        return False
    item_count = len(re.findall(r"\bitem\s+\d+[a-z]?\b", lowered))
    section_refs = len(re.findall(r"\b\d+(?:\.\d+){1,3}\b", lowered))
    return item_count >= 5 and section_refs >= 8


def is_too_short(obj: dict, text: str) -> bool:
    object_type = obj.get("object_type")
    length = len(clean_text(text))
    if object_type == "paragraph":
        return length < 40
    if object_type == "heading":
        return length < 8
    return False


def weak_table(obj: dict) -> bool:
    if obj.get("object_type") != "table":
        return False
    try:
        return int(obj.get("numeric_cell_count") or 0) < 3
    except Exception:
        return True


def drop_reason(obj: dict) -> str | None:
    object_type = obj.get("object_type")
    text = obj.get("text") or ""
    page = int(obj.get("page") or 0)
    page_type = obj.get("page_type") or ""

    if object_type not in KEEP_TYPES:
        return "unsupported_object_type"
    if object_type == "table_candidate":
        return "duplicate_table_candidate"
    if weak_table(obj):
        return "weak_table"
    if object_type in {"paragraph", "heading"}:
        if is_cross_reference_noise(text, page_type):
            return "cross_reference"
        if is_too_short(obj, text):
            return "too_short"
        if looks_like_toc(text, page, page_type):
            return "table_of_contents"
        if is_cover_noise(text, page, page_type):
            return "cover_or_form_noise"
    return None


def retrieval_text(obj: dict) -> str:
    prefix = (
        f"Equinor annual report {obj.get('report_year')}, "
        f"page {obj.get('page')}, {obj.get('object_type')}."
    )
    text = clean_text(obj.get("text") or "")
    if obj.get("object_type") == "table":
        cells = obj.get("numeric_cell_count")
        complexity = obj.get("table_complexity")
        if text:
            return f"{prefix} Table with {cells} numeric cells, complexity {complexity}. {text}"
        return f"{prefix} Table with {cells} numeric cells, complexity {complexity}."
    return f"{prefix} {text}"


def build_unit(obj: dict) -> dict:
    return {
        "unit_id": obj["object_id"],
        "source_object_id": obj["object_id"],
        "document_id": obj["document_id"],
        "report_year": obj["report_year"],
        "page": obj["page"],
        "object_type": obj["object_type"],
        "text": clean_text(obj.get("text") or ""),
        "retrieval_text": retrieval_text(obj),
        "metadata": {
            "page_type": obj.get("page_type"),
            "reading_order": obj.get("reading_order"),
            "bbox": obj.get("bbox"),
            "quality_flags": obj.get("quality_flags", []),
            "table_complexity": obj.get("table_complexity"),
            "numeric_cell_count": obj.get("numeric_cell_count"),
        },
    }


def main() -> None:
    if not OBJECTS.exists():
        raise FileNotFoundError(f"Run 04_objects first: {OBJECTS}")

    units = []
    summary = {
        "input_objects": 0,
        "kept_units": 0,
        "kept_by_type": Counter(),
        "dropped_by_reason": Counter(),
        "kept_by_year": Counter(),
    }

    for obj in read_jsonl(OBJECTS):
        summary["input_objects"] += 1
        reason = drop_reason(obj)
        if reason:
            summary["dropped_by_reason"][reason] += 1
            continue
        unit = build_unit(obj)
        units.append(unit)
        summary["kept_units"] += 1
        summary["kept_by_type"][unit["object_type"]] += 1
        summary["kept_by_year"][str(unit["report_year"])] += 1

    write_jsonl(RAG_UNITS, units)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    serializable = {
        "input_objects": summary["input_objects"],
        "kept_units": summary["kept_units"],
        "kept_by_type": dict(summary["kept_by_type"]),
        "dropped_by_reason": dict(summary["dropped_by_reason"]),
        "kept_by_year": dict(sorted(summary["kept_by_year"].items())),
        "output": str(RAG_UNITS),
    }
    SUMMARY.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    print(f"Wrote {len(units)} RAG units to {RAG_UNITS}")
    print(f"Wrote summary to {SUMMARY}")


if __name__ == "__main__":
    main()
