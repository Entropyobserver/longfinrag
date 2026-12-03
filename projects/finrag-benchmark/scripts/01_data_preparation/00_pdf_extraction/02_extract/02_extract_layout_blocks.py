"""Extract layout blocks with bbox and deterministic object IDs."""

from __future__ import annotations

import csv
import importlib.util
import json
import re
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
PAGES = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "01_audit" / "page_classification.csv"
OUT = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "02_extract" / "layout_blocks.jsonl"
PIPELINE_VERSION = "pdf_extraction_v1"


def optional_import(name: str):
    if importlib.util.find_spec(name) is None:
        return None
    return __import__(name)


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def pdf_path(document_id: str) -> Path:
    year = re.search(r"(20\d{2})", document_id).group(1)
    return PROJECT_ROOT.parents[1] / "data" / "reports" / "en" / f"{year}_annual_report_equinor.pdf"


def classify_block(text: str, bbox: list[float], page_height: float) -> str:
    clean = " ".join((text or "").split())
    if not clean:
        return "unknown"
    y0, y1 = bbox[1], bbox[3]
    if y0 < page_height * 0.08:
        return "header"
    if y1 > page_height * 0.92:
        return "footer"
    if len(clean) < 90 and (clean.isupper() or re.match(r"^\d+(\.\d+)*\s+\S+", clean)):
        return "heading"
    if len(re.findall(r"\d", clean)) > 30:
        return "table_candidate"
    return "paragraph"


def make_id(document_id: str, page: int, object_type: str, order: int) -> str:
    return f"{document_id}_p{page:03d}_{object_type}{order:02d}"


def clean_text(text: str) -> str:
    lines = [" ".join(line.split()) for line in (text or "").splitlines()]
    return "\n".join(line for line in lines if line)


def main() -> None:
    fitz = optional_import("fitz")
    if fitz is None:
        raise RuntimeError("PyMuPDF is required for layout extraction.")
    if not PAGES.exists():
        raise FileNotFoundError(f"Run 03_classify_pages.py first: {PAGES}")

    pages_by_doc = defaultdict(list)
    for row in read_csv(PAGES):
        if row["page"]:
            pages_by_doc[row["document_id"]].append(row)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        for document_id, rows in pages_by_doc.items():
            doc = fitz.open(str(pdf_path(document_id)))
            try:
                for row in rows:
                    page_num = int(row["page"])
                    if page_num < 1 or page_num > len(doc):
                        continue
                    page = doc[page_num - 1]
                    blocks = page.get_text("blocks") or []
                    sorted_blocks = sorted(blocks, key=lambda item: (round(item[1], 1), round(item[0], 1)))
                    type_counts = {}
                    for reading_order, block in enumerate(sorted_blocks, 1):
                        x0, y0, x1, y1, text = block[:5]
                        object_type = classify_block(text, [x0, y0, x1, y1], page.rect.height)
                        type_counts[object_type] = type_counts.get(object_type, 0) + 1
                        cleaned_text = clean_text(text)
                        record = {
                            "object_id": make_id(row["document_id"], page_num, object_type, type_counts[object_type]),
                            "document_id": row["document_id"],
                            "report_year": int(row["report_year"]),
                            "page": page_num,
                            "page_type": row["page_type"],
                            "object_type": object_type,
                            "bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                            "reading_order": reading_order,
                            "section_path": [],
                            "text": cleaned_text,
                            "line_count": len(cleaned_text.splitlines()),
                            "numeric_token_count": len(re.findall(r"(?<!\w)-?\d[\d,.\s]*%?", cleaned_text)),
                            "source_tool": "PyMuPDF",
                            "tool_version": getattr(fitz, "__version__", "unknown"),
                            "pipeline_version": PIPELINE_VERSION,
                        }
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            finally:
                doc.close()
    print(f"Wrote layout blocks to {OUT}")


if __name__ == "__main__":
    main()



