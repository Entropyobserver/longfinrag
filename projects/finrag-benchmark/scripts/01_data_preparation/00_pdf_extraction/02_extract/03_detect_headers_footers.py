"""Detect repeated header and footer candidates from layout blocks."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
BLOCKS = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "02_extract" / "layout_blocks.jsonl"
OUT = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "02_extract" / "header_footer_candidates.jsonl"


def normalize(text: str) -> str:
    return " ".join((text or "").lower().split())


def main() -> None:
    if not BLOCKS.exists():
        raise FileNotFoundError(f"Run 02_extract_layout_blocks.py first: {BLOCKS}")

    records = [json.loads(line) for line in BLOCKS.read_text(encoding="utf-8").splitlines() if line.strip()]
    pages_by_doc = defaultdict(set)
    counts = Counter()
    examples = {}

    for record in records:
        pages_by_doc[record["document_id"]].add(record["page"])
        if record["object_type"] not in {"header", "footer"}:
            continue
        key = (record["document_id"], record["object_type"], normalize(record["text"]))
        counts[key] += 1
        examples[key] = record

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        for key, count in counts.items():
            document_id, object_type, text = key
            ratio = count / max(1, len(pages_by_doc[document_id]))
            if ratio < 0.25:
                continue
            example = examples[key]
            handle.write(json.dumps({
                "document_id": document_id,
                "object_type": object_type,
                "text": example["text"],
                "appears_on_page_ratio": round(ratio, 4),
                "boilerplate": True,
                "include_in_retrieval": False,
                "example_object_id": example["object_id"],
            }, ensure_ascii=False) + "\n")
    print(f"Wrote header/footer candidates to {OUT}")


if __name__ == "__main__":
    main()



