"""Build a small HTML guide for reviewing gold annotation pages."""

from __future__ import annotations

import csv
import html
import json
import re
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
GOLD_DIR = PROJECT_ROOT.parents[1] / "data" / "01_data_preparation" / "00_pdf_extraction" / "03_gold"
RESULT_DIR = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "03_gold"
GOLD_PAGES = GOLD_DIR / "gold_pages.csv"
INVENTORY = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "01_audit" / "pdf_inventory.csv"
LAYOUT_BLOCKS = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "02_extract" / "layout_blocks.jsonl"
OUT = GOLD_DIR / "gold_annotation_review.html"

NUMBER_RE = re.compile(r"\b\d{1,3}(?:[,.]\d{3})*(?:\.\d+)?%?\b|\b\d+(?:\.\d+)?%?\b")


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_pdf_paths() -> dict[str, str]:
    return {row["document_id"]: row["pdf_path"] for row in read_csv(INVENTORY)}


def load_page_blocks(selected_keys: set[tuple[str, int]]) -> dict[tuple[str, int], list[dict]]:
    blocks = defaultdict(list)
    for block in read_jsonl(LAYOUT_BLOCKS):
        key = (block["document_id"], int(block["page"]))
        if key in selected_keys and block.get("text", "").strip():
            blocks[key].append(block)
    for key in blocks:
        blocks[key].sort(key=lambda item: item.get("reading_order", 999999))
    return blocks


def compact_text(blocks: list[dict], limit: int = 2200) -> str:
    parts = []
    for block in blocks:
        label = block.get("object_type", "block")
        text = " ".join(block.get("text", "").split())
        if text:
            parts.append(f"[{label}] {text}")
    joined = "\n\n".join(parts)
    return joined[:limit] + ("..." if len(joined) > limit else "")


def numeric_tokens(blocks: list[dict], limit: int = 40) -> list[str]:
    seen = []
    for block in blocks:
        for token in NUMBER_RE.findall(block.get("text", "")):
            if token not in seen:
                seen.append(token)
            if len(seen) >= limit:
                return seen
    return seen


def main() -> None:
    if not GOLD_PAGES.exists():
        raise FileNotFoundError(f"Run 01_select_gold_pages.py first: {GOLD_PAGES}")
    if not INVENTORY.exists():
        raise FileNotFoundError(f"Run 01_build_pdf_inventory.py first: {INVENTORY}")
    if not LAYOUT_BLOCKS.exists():
        raise FileNotFoundError(f"Run 02_extract_layout_blocks.py first: {LAYOUT_BLOCKS}")

    pages = read_csv(GOLD_PAGES)
    keys = {(row["document_id"], int(row["page"])) for row in pages}
    pdf_paths = load_pdf_paths()
    blocks_by_page = load_page_blocks(keys)

    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in pages:
        page = int(row["page"])
        key = (row["document_id"], page)
        blocks = blocks_by_page.get(key, [])
        pdf_path = pdf_paths.get(row["document_id"], "")
        pdf_link = (PROJECT_ROOT.parents[1] / pdf_path).as_uri() + f"#page={page}" if pdf_path else ""
        numbers = ", ".join(numeric_tokens(blocks))
        text = html.escape(compact_text(blocks))
        rows.append(f"""
        <section class="page">
          <div class="meta">
            <strong>{html.escape(row["gold_page_id"])}</strong>
            <span>{html.escape(row["document_id"])}</span>
            <span>year {html.escape(row["report_year"])}</span>
            <span>page {page}</span>
            <span>{html.escape(row["page_type"])}</span>
            <a href="{html.escape(pdf_link)}">open PDF page</a>
          </div>
          <div class="checklist">
            <label><input type="checkbox"> Text complete</label>
            <label><input type="checkbox"> Numbers correct</label>
            <label><input type="checkbox"> Reading order correct</label>
            <label><input type="checkbox"> Tables checked</label>
            <label><input type="checkbox"> Visual label checked</label>
          </div>
          <p class="numbers"><b>Extracted numbers:</b> {html.escape(numbers)}</p>
          <pre>{text}</pre>
        </section>
        """)

    content = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Gold Annotation Review</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #1f2933; background: #f7f8fa; }}
    h1 {{ font-size: 24px; margin-bottom: 4px; }}
    .note {{ color: #52606d; margin-bottom: 20px; }}
    .page {{ background: white; border: 1px solid #d9e2ec; border-radius: 6px; padding: 16px; margin-bottom: 16px; }}
    .meta {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 10px; }}
    .meta span, .meta strong {{ background: #eef2f7; padding: 4px 8px; border-radius: 4px; }}
    .checklist {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 10px 0; }}
    .numbers {{ color: #334e68; }}
    pre {{ white-space: pre-wrap; background: #f2f4f7; padding: 12px; border-radius: 4px; max-height: 360px; overflow: auto; }}
    a {{ color: #0b5cab; }}
  </style>
</head>
<body>
  <h1>Gold Annotation Review</h1>
  <p class="note">Use this page as a reading guide. Write final annotations in the CSV/JSONL templates under data/01_data_preparation/00_pdf_extraction/03_gold.</p>
  {''.join(rows)}
</body>
</html>
"""
    OUT.write_text(content, encoding="utf-8")
    print(f"Wrote review HTML to {OUT}")


if __name__ == "__main__":
    main()
