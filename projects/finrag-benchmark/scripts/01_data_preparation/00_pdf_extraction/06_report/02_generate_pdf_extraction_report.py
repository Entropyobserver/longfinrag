"""Generate a concise Markdown PDF extraction report."""

from __future__ import annotations

import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
RESULTS = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction"
OBJECTS = PROJECT_ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "04_objects"
RAG_READY = PROJECT_ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "05_indexing"
OUT = RESULTS / "06_report" / "pdf_extraction_report.md"


def count_csv(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", newline="", encoding="utf-8") as handle:
        return max(0, sum(1 for _ in csv.DictReader(handle)))


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def sum_bool_csv(path: Path, field: str) -> int:
    if not path.exists():
        return 0
    total = 0
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if str(row.get(field, "")).lower() == "true":
                total += 1
    return total


def main() -> None:
    lines = [
        "# PDF Extraction Report",
        "",
        "## Corpus",
        "",
        f"- Reports: {count_csv(RESULTS / '01_audit' / 'pdf_inventory.csv')}",
        f"- Page audit rows: {count_csv(RESULTS / '01_audit' / 'page_text_layer_audit.csv')}",
        f"- Classified pages: {count_csv(RESULTS / '01_audit' / 'page_classification.csv')}",
        f"- OCR candidates: {sum_bool_csv(RESULTS / '01_audit' / 'page_text_layer_audit.csv', 'ocr_required')}",
        "",
        "## Extraction Outputs",
        "",
        f"- Layout blocks: {count_jsonl(RESULTS / '02_extract' / 'layout_blocks.jsonl')}",
        f"- Header/footer candidates: {count_jsonl(RESULTS / '02_extract' / 'header_footer_candidates.jsonl')}",
        f"- Table candidates: {count_csv(RESULTS / '02_extract' / 'table_extraction_comparison.csv')}",
        f"- Visual readiness rows: {count_csv(RESULTS / '02_extract' / 'multimodal_readiness.csv')}",
        "",
        "## Document Objects",
        "",
        f"- Page objects: {count_jsonl(OBJECTS / 'page_objects.jsonl')}",
        f"- Block objects: {count_jsonl(OBJECTS / 'block_objects.jsonl')}",
        f"- Paragraph objects: {count_jsonl(OBJECTS / 'paragraph_objects.jsonl')}",
        f"- Table objects: {count_jsonl(OBJECTS / 'table_objects.jsonl')}",
        f"- Figure candidates: {count_jsonl(OBJECTS / 'figure_candidates.jsonl')}",
        f"- All document objects: {count_jsonl(OBJECTS / 'all_document_objects.jsonl')}",
        "",
        "## RAG-Ready Corpus",
        "",
        f"- RAG units: {count_jsonl(RAG_READY / 'rag_units.jsonl')}",
        "",
        "## Notes",
        "",
        "- Proxy metrics must not be reported as final human-verified metrics.",
        "- Fill gold annotation files before final numeric recall, reading order, and visual threshold claims.",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote report to {OUT}")


if __name__ == "__main__":
    main()



