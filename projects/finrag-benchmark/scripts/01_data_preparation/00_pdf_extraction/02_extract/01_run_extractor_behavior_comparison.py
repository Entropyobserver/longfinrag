"""Compare PDF extractor behavior without treating any extractor as gold.

This script is for engineering selection of a primary PDF parser. It reports
tool behavior, output volume, numeric-token output, runtime, and pairwise
overlap between extractors. It does not report extraction accuracy.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
PAGES = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "01_audit" / "page_classification.csv"
REPORT_DIR = PROJECT_ROOT.parents[1] / "data" / "reports" / "en"
OUT_DIR = PROJECT_ROOT / "results" / "01_data_preparation" / "00_pdf_extraction" / "02_extract"
BEHAVIOR_CSV = OUT_DIR / "extractor_behavior_comparison.csv"
PAIRWISE_CSV = OUT_DIR / "extractor_pairwise_overlap.csv"
SUMMARY_JSON = OUT_DIR / "extractor_behavior_summary.json"
PIPELINE_VERSION = "pdf_extraction_v1"
PAGES_PER_TYPE = 5


def optional_import(name: str):
    if importlib.util.find_spec(name) is None:
        return None
    return __import__(name)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9%]+", normalize(text).lower()))


def numeric_tokens(text: str) -> set[str]:
    return set(re.findall(r"(?<!\w)-?\d[\d,.\s]*%?", text or ""))


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def get_pdf_path(document_id: str) -> Path:
    year = re.search(r"(20\d{2})", document_id).group(1)
    return REPORT_DIR / f"{year}_annual_report_equinor.pdf"


def build_extractors() -> dict[str, tuple[str, object]]:
    extractors: dict[str, tuple[str, object]] = {}

    fitz = optional_import("fitz")
    if fitz:
        extractors["PyMuPDF"] = (getattr(fitz, "__version__", "unknown"), fitz)

    pypdf = optional_import("pypdf")
    if pypdf:
        extractors["pypdf"] = (getattr(pypdf, "__version__", "unknown"), pypdf)

    pdfplumber = optional_import("pdfplumber")
    if pdfplumber:
        extractors["pdfplumber"] = (getattr(pdfplumber, "__version__", "unknown"), pdfplumber)

    return extractors


def extract_pages(tool: str, module: object, pdf_path: Path, pages: list[int]) -> dict[int, str]:
    if tool == "PyMuPDF":
        doc = module.open(str(pdf_path))
        try:
            return {page: doc[page - 1].get_text("text") or "" for page in pages}
        finally:
            doc.close()

    if tool == "pypdf":
        reader = module.PdfReader(str(pdf_path))
        return {page: reader.pages[page - 1].extract_text() or "" for page in pages}

    if tool == "pdfplumber":
        with module.open(str(pdf_path)) as pdf:
            return {page: pdf.pages[page - 1].extract_text() or "" for page in pages}

    raise ValueError(f"Unsupported extractor: {tool}")


def choose_sample(rows: list[dict], per_type: int = PAGES_PER_TYPE) -> list[dict]:
    selected = []
    counts: dict[str, int] = {}
    for row in rows:
        page_type = row.get("page_type", "")
        page = row.get("page", "")
        if not page:
            continue
        counts[page_type] = counts.get(page_type, 0)
        if counts[page_type] < per_type:
            selected.append(row)
            counts[page_type] += 1
    return selected


def mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 6) if values else None


def main() -> None:
    if not PAGES.exists():
        raise FileNotFoundError(f"Missing page classification file: {PAGES}")

    extractors = build_extractors()
    if not extractors:
        raise RuntimeError("No supported PDF extraction libraries are installed.")

    samples = choose_sample(read_csv(PAGES))
    samples_by_doc: dict[str, list[dict]] = defaultdict(list)
    for sample in samples:
        samples_by_doc[sample["document_id"]].append(sample)

    behavior_rows: list[dict] = []
    pairwise_rows: list[dict] = []

    for document_id, doc_samples in samples_by_doc.items():
        pdf_path = get_pdf_path(document_id)
        pages = sorted({int(sample["page"]) for sample in doc_samples})
        extracted_by_tool: dict[str, dict[int, str]] = {}
        errors_by_tool: dict[str, str] = {}
        runtime_by_tool: dict[str, float] = {}

        for tool, (version, module) in extractors.items():
            start = time.perf_counter()
            print(f"Extracting {document_id} with {tool} on {len(pages)} pages", flush=True)
            try:
                extracted_by_tool[tool] = extract_pages(tool, module, pdf_path, pages)
                errors_by_tool[tool] = ""
            except Exception as exc:
                extracted_by_tool[tool] = {}
                errors_by_tool[tool] = str(exc)
            runtime_by_tool[tool] = time.perf_counter() - start

        for sample in doc_samples:
            page = int(sample["page"])
            page_outputs: dict[str, str] = {}

            for tool, (version, _module) in extractors.items():
                text = extracted_by_tool.get(tool, {}).get(page, "")
                success = not errors_by_tool.get(tool) and page in extracted_by_tool.get(tool, {})
                norm_text = normalize(text)
                tok = tokens(text)
                nums = numeric_tokens(text)
                page_outputs[tool] = text if success else ""
                behavior_rows.append({
                    "document_id": sample["document_id"],
                    "report_year": sample["report_year"],
                    "page": page,
                    "page_type": sample["page_type"],
                    "tool": tool,
                    "tool_version": version,
                    "success": success,
                    "empty_output": success and not bool(norm_text),
                    "text_length": len(norm_text),
                    "token_count": len(tok),
                    "numeric_token_count": len(nums),
                    "runtime_seconds": round(runtime_by_tool.get(tool, 0.0) / max(1, len(pages)), 6),
                    "pipeline_version": PIPELINE_VERSION,
                    "error": errors_by_tool.get(tool, ""),
                })

            tools = list(extractors.keys())
            for index, tool_a in enumerate(tools):
                for tool_b in tools[index + 1:]:
                    text_a = page_outputs.get(tool_a, "")
                    text_b = page_outputs.get(tool_b, "")
                    len_a = len(normalize(text_a))
                    len_b = len(normalize(text_b))
                    pairwise_rows.append({
                        "document_id": sample["document_id"],
                        "report_year": sample["report_year"],
                        "page": page,
                        "page_type": sample["page_type"],
                        "tool_a": tool_a,
                        "tool_b": tool_b,
                        "token_jaccard": round(jaccard(tokens(text_a), tokens(text_b)), 6),
                        "numeric_jaccard": round(jaccard(numeric_tokens(text_a), numeric_tokens(text_b)), 6),
                        "length_ratio_a_to_b": round(len_a / max(1, len_b), 6),
                        "pipeline_version": PIPELINE_VERSION,
                    })

    behavior_fields = [
        "document_id", "report_year", "page", "page_type", "tool", "tool_version",
        "success", "empty_output", "text_length", "token_count",
        "numeric_token_count", "runtime_seconds", "pipeline_version", "error",
    ]
    pairwise_fields = [
        "document_id", "report_year", "page", "page_type", "tool_a", "tool_b",
        "token_jaccard", "numeric_jaccard", "length_ratio_a_to_b",
        "pipeline_version",
    ]
    write_csv(BEHAVIOR_CSV, behavior_rows, behavior_fields)
    write_csv(PAIRWISE_CSV, pairwise_rows, pairwise_fields)

    summary = {
        "sample": {
            "sampled_pages": len(samples),
            "sample_strategy": f"up to {PAGES_PER_TYPE} pages per page_type from page_classification.csv",
            "page_type_counts": dict(sorted({
                page_type: sum(1 for row in samples if row["page_type"] == page_type)
                for page_type in {row["page_type"] for row in samples}
            }.items())),
        },
        "tools": {},
        "pairwise_overlap": {},
        "interpretation": (
            "These are extractor behavior and overlap diagnostics for engineering "
            "selection. They are not extraction accuracy metrics because no human "
            "gold text is used in this comparison."
        ),
    }

    for tool in sorted({row["tool"] for row in behavior_rows}):
        rows = [row for row in behavior_rows if row["tool"] == tool]
        successes = [row for row in rows if row["success"] is True]
        summary["tools"][tool] = {
            "pages": len(rows),
            "successful_pages": len(successes),
            "success_rate": round(len(successes) / max(1, len(rows)), 6),
            "empty_output_rate": round(sum(row["empty_output"] is True for row in rows) / max(1, len(rows)), 6),
            "mean_text_length": mean([float(row["text_length"]) for row in successes]),
            "mean_token_count": mean([float(row["token_count"]) for row in successes]),
            "mean_numeric_token_count": mean([float(row["numeric_token_count"]) for row in successes]),
            "mean_runtime_seconds_per_page": mean([float(row["runtime_seconds"]) for row in successes]),
        }

    pair_keys = sorted({(row["tool_a"], row["tool_b"]) for row in pairwise_rows})
    for tool_a, tool_b in pair_keys:
        rows = [row for row in pairwise_rows if row["tool_a"] == tool_a and row["tool_b"] == tool_b]
        summary["pairwise_overlap"][f"{tool_a}__{tool_b}"] = {
            "pages": len(rows),
            "mean_token_jaccard": mean([float(row["token_jaccard"]) for row in rows]),
            "mean_numeric_jaccard": mean([float(row["numeric_jaccard"]) for row in rows]),
            "mean_length_ratio_a_to_b": mean([float(row["length_ratio_a_to_b"]) for row in rows]),
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {len(behavior_rows)} rows to {BEHAVIOR_CSV}")
    print(f"Wrote {len(pairwise_rows)} rows to {PAIRWISE_CSV}")
    print(f"Wrote summary to {SUMMARY_JSON}")


if __name__ == "__main__":
    main()
