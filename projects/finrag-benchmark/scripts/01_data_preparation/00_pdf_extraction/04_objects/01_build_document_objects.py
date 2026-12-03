"""Build page, block, paragraph, table, and figure candidate objects."""

from __future__ import annotations

import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
AUDIT = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "01_audit" / "page_text_layer_audit.csv"
BLOCKS = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "02_extract" / "layout_blocks.jsonl"
HEADER_FOOTER = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "02_extract" / "header_footer_candidates.jsonl"
TABLES = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "02_extract" / "table_extraction_comparison.csv"
VISUAL = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "02_extract" / "multimodal_readiness.csv"
OUT_DIR = PROJECT_ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "04_objects"


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def boilerplate_ids() -> set[str]:
    return {row["example_object_id"] for row in read_jsonl(HEADER_FOOTER) if row.get("example_object_id")}


def retrieval_ready_block(row: dict, boilerplate: set[str]) -> dict:
    out = dict(row)
    flags = set(out.get("quality_flags", []))
    text = (out.get("text") or "").strip()
    object_type = out.get("object_type")

    include = bool(text) and object_type in {"paragraph", "heading", "table_candidate"}
    if object_type in {"header", "footer"} or out.get("object_id") in boilerplate:
        include = False
        flags.add("boilerplate_candidate")
    if object_type == "unknown":
        include = False
        flags.add("empty_or_non_text")

    out["include_in_retrieval"] = include
    out["quality_flags"] = sorted(flags)
    return out


def main() -> None:
    boilerplate = boilerplate_ids()

    page_objects = []
    for row in read_csv(AUDIT):
        if not row.get("page"):
            continue
        page_objects.append({
            "object_id": f"{row['document_id']}_p{int(row['page']):03d}_page01",
            "document_id": row["document_id"],
            "report_year": int(row["report_year"]),
            "page": int(row["page"]),
            "object_type": "page",
            "text_layer_status": row["text_layer_status"],
            "include_in_retrieval": False,
            "quality_flags": [],
        })

    block_objects = [retrieval_ready_block(row, boilerplate) for row in read_jsonl(BLOCKS)]
    paragraph_objects = [row for row in block_objects if row.get("object_type") == "paragraph"]
    blocks_by_id = {row["object_id"]: row for row in block_objects if row.get("object_id")}

    table_objects = []
    for row in read_csv(TABLES):
        source_block = blocks_by_id.get(row["object_id"], {})
        table_objects.append({
            "object_id": row["object_id"],
            "document_id": row["document_id"],
            "report_year": int(row["report_year"]),
            "page": int(row["page"]),
            "object_type": "table",
            "page_type": source_block.get("page_type"),
            "bbox": source_block.get("bbox"),
            "reading_order": source_block.get("reading_order"),
            "text": source_block.get("text", ""),
            "table_complexity": row["table_complexity"],
            "numeric_cell_count": int(row["numeric_cell_count"]),
            "include_in_retrieval": True,
            "quality_flags": ["table_candidate"],
        })

    figure_objects = []
    for row in read_csv(VISUAL):
        if str(row.get("visual_candidate", "")).lower() != "true":
            continue
        figure_objects.append({
            "object_id": f"{row['document_id']}_p{int(row['page']):03d}_figure01",
            "document_id": row["document_id"],
            "report_year": int(row["report_year"]),
            "page": int(row["page"]),
            "object_type": "figure_candidate",
            "visual_score": float(row["visual_score"]),
            "include_in_retrieval": False,
            "quality_flags": ["visual_candidate"],
        })

    write_jsonl(OUT_DIR / "page_objects.jsonl", page_objects)
    write_jsonl(OUT_DIR / "block_objects.jsonl", block_objects)
    write_jsonl(OUT_DIR / "paragraph_objects.jsonl", paragraph_objects)
    write_jsonl(OUT_DIR / "table_objects.jsonl", table_objects)
    write_jsonl(OUT_DIR / "figure_candidates.jsonl", figure_objects)
    write_jsonl(
        OUT_DIR / "all_document_objects.jsonl",
        page_objects + block_objects + table_objects + figure_objects,
    )
    print(f"Wrote document objects to {OUT_DIR}")


if __name__ == "__main__":
    main()



